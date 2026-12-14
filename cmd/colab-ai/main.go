package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/UmmItKin/google-colab/internal/colab"
	"github.com/UmmItKin/google-colab/internal/config"
	"github.com/UmmItKin/google-colab/internal/remote"
	"github.com/UmmItKin/google-colab/internal/ui"
)

func main() {
	isTTY := isTerminal(os.Stdout) && isTerminal(os.Stdin)
	bar := &ui.Bar{Out: os.Stdout, IsTTY: isTTY}
	runner := &colab.Runner{
		Bar:    bar,
		Stdin:  os.Stdin,
		Stdout: os.Stdout,
		Stderr: os.Stderr,
		IsTTY:  isTTY,
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if err := dispatch(ctx, os.Args[1:], runner, bar); err != nil {
		bar.Err(os.Stderr, err.Error())
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			os.Exit(exitErr.ExitCode())
		}
		os.Exit(1)
	}
}

func dispatch(ctx context.Context, args []string, runner *colab.Runner, bar *ui.Bar) error {
	if len(args) == 0 {
		printUsage()
		return errors.New("missing subcommand")
	}

	switch args[0] {
	case "llm":
		return runLLM(ctx, args[1:], runner, bar)
	case "claude":
		return runClaude(ctx, args[1:])
	case "video":
		return runVideo(ctx, args[1:], runner, bar)
	case "stop":
		return runStop(args[1:], runner)
	case "init":
		return runInit(bar)
	case "-h", "--help", "help":
		printUsage()
		return nil
	default:
		printUsage()
		return fmt.Errorf("unknown subcommand %q", args[0])
	}
}

func printUsage() {
	fmt.Fprintln(os.Stderr, `Usage:
  colab-ai llm [--gpu T4|L4|G4|H100|A100] [--session llm] [--model-url URL] [--ctx 65536] [--ssh] [--keep-alive] [--oneshot] [--drive] [claude flags...]
  colab-ai claude [https://...|http://127.0.0.1:18080] [claude args...]
  colab-ai video <file|url> [--gpu T4|L4|G4|H100|A100] [--session video] [--model-url URL] [--mmproj-url URL] [--whisper turbo] [--lang "..."] [-o output/name.transcript.md] [--ssh] [--oneshot] [--drive]
  colab-ai stop [--session llm] [--all]
  colab-ai init`)
}

var (
	sshLocalPort            = 18080
	keepAliveHealthInterval = 30 * time.Second
	keepAlivePingInterval   = 4 * time.Minute
)

func runLLM(ctx context.Context, args []string, runner *colab.Runner, bar *ui.Bar) error {
	fs := flag.NewFlagSet("llm", flag.ContinueOnError)
	gpu := fs.String("gpu", envOr("COLAB_GPU", "T4"), "GPU accelerator")
	session := fs.String("session", envOr("COLAB_SESSION", "llm"), "Colab session name")
	modelURL := fs.String("model-url", "", "Override GGUF download URL")
	ctxSize := fs.String("ctx", "", "Override llama-server context size")
	oneshot := fs.Bool("oneshot", false, "Open claude and stop session on exit")
	drive := fs.Bool("drive", false, "Mount Google Drive cache")
	sshMode := fs.Bool("ssh", false, "Tunnel via colab ssh instead of Cloudflare")
	keepAlive := fs.Bool("keep-alive", false, "Periodically ping Colab session and /health")

	valueFlags := map[string]bool{"gpu": true, "session": true, "model-url": true, "ctx": true}
	boolFlags := map[string]bool{"oneshot": true, "drive": true, "ssh": true, "keep-alive": true, "h": true, "help": true}
	known, claudeArgs := splitKnownFlags(args, valueFlags, boolFlags)
	if err := fs.Parse(known); err != nil {
		return err
	}
	if !*oneshot && len(claudeArgs) > 0 {
		return fmt.Errorf("unknown flags %v (pass --oneshot to forward flags to claude)", claudeArgs)
	}
	if err := colab.ValidateGPU(*gpu); err != nil {
		return err
	}

	var privKey, pubKey string
	if *sshMode {
		var err error
		privKey, pubKey, err = colab.FindSSHKey("")
		if err != nil {
			return err
		}
	}

	cfg, err := config.Load(config.DefaultPath())
	if err != nil {
		return err
	}
	if *sshMode {
		localURL := fmt.Sprintf("http://127.0.0.1:%d", sshLocalPort)
		cfg.BaseURL = localURL
		cfg.Vars["ANTHROPIC_BASE_URL"] = localURL
		if cfg.Model == "" {
			cfg.Model = "defiant-fable"
			cfg.Vars["ANTHROPIC_MODEL"] = cfg.Model
		}
	} else if err := cfg.ValidateLLM(); err != nil {
		return err
	}

	if *oneshot {
		defer func() {
			bar.Newline()
			bar.Info(fmt.Sprintf("Stopping session %s...", *session))
			_ = runner.Stop(*session)
		}()
	}

	var tun *colab.Tunnel
	var tunMu sync.Mutex
	if runner.CheckHealth(ctx, cfg.BaseURL) {
		bar.Draw(100, "Already up at "+cfg.BaseURL)
		bar.Newline()
	} else {
		if err := runner.EnsureSession(ctx, *session, *gpu, *drive); err != nil {
			return err
		}
		envs := map[string]string{
			"LLAMA_API_KEY": cfg.AuthToken,
			"LLM_MODEL_URL": firstNonEmpty(*modelURL, cfg.LLMModelURL),
			"LLM_ALIAS":     cfg.Model,
			"LLM_CTX":       firstNonEmpty(*ctxSize, cfg.LLMCtx),
		}
		if *sshMode {
			envs["SSH_MODE"] = "1"
		} else {
			envs["CLOUDFLARE_TUNNEL_TOKEN"] = cfg.CloudflareToken
		}
		if err := runner.StreamExec(ctx, *session, envs, remote.ServePy); err != nil {
			return err
		}
		if *sshMode {
			bar.Draw(99, "Opening SSH port forward...")
			tun, err = runner.StartSSHTunnel(ctx, *session, sshLocalPort, 18080, privKey, pubKey)
			if err != nil {
				return err
			}
			defer func() {
				tunMu.Lock()
				t := tun
				tunMu.Unlock()
				t.Stop()
			}()
		} else if err := runner.WaitHealth(ctx, cfg.BaseURL, 15); err != nil {
			return err
		}
		bar.Draw(100, "Ready at "+cfg.BaseURL)
		bar.Newline()
	}

	var reconnect func(context.Context) error
	if *sshMode && tun != nil {
		reconnect = func(rctx context.Context) error {
			tunMu.Lock()
			old := tun
			tun = nil
			tunMu.Unlock()
			old.Stop()
			if err := runner.PingSession(rctx, *session); err != nil {
				return err
			}
			next, err := runner.StartSSHTunnel(rctx, *session, sshLocalPort, 18080, privKey, pubKey)
			if err != nil {
				return err
			}
			tunMu.Lock()
			tun = next
			tunMu.Unlock()
			return nil
		}
	}

	if *oneshot {
		if *keepAlive {
			kaCtx, cancelKA := context.WithCancel(ctx)
			defer cancelKA()
			go runner.KeepAlive(kaCtx, *session, cfg.BaseURL, keepAliveHealthInterval, keepAlivePingInterval, reconnect)
		}
		return execClaude(ctx, cfg, claudeArgs)
	}
	if *keepAlive {
		bar.OK("Keep-alive active for "+cfg.BaseURL, "other terminal: colab-ai claude "+cfg.BaseURL+" (Ctrl+C to stop)")
		runner.KeepAlive(ctx, *session, cfg.BaseURL, keepAliveHealthInterval, keepAlivePingInterval, reconnect)
		return nil
	}
	if tun != nil {
		bar.OK("Tunnel ready at "+cfg.BaseURL, "other terminal: colab-ai claude "+cfg.BaseURL+" (Ctrl+C to close)")
		errCh := make(chan error, 1)
		go func() { errCh <- tun.Wait() }()
		select {
		case <-ctx.Done():
			return nil
		case err := <-errCh:
			return err
		}
	}
	if *sshMode {
		bar.OK("Run colab-ai claude "+cfg.BaseURL, "stop later: colab-ai stop --session "+*session)
		return nil
	}
	bar.OK("Run colab-ai claude", "stop later: colab-ai stop --session "+*session)
	return nil
}

func runClaude(ctx context.Context, args []string) error {
	cfg, err := config.Load(config.DefaultPath())
	if err != nil {
		return err
	}
	if len(args) > 0 && config.IsSupportedBaseURL(args[0]) {
		cfg.BaseURL = strings.TrimRight(args[0], "/")
		cfg.Vars["ANTHROPIC_BASE_URL"] = cfg.BaseURL
		args = args[1:]
	}
	if err := cfg.ValidateClaude(); err != nil {
		return err
	}
	return execClaude(ctx, cfg, args)
}

func execClaude(ctx context.Context, cfg config.Config, args []string) error {
	if err := cfg.ValidateClaude(); err != nil {
		return err
	}
	cmd := exec.CommandContext(ctx, "claude", args...)
	cmd.Env = cfg.EnvForClaude(os.Environ())
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func runVideo(ctx context.Context, args []string, runner *colab.Runner, bar *ui.Bar) error {
	fs := flag.NewFlagSet("video", flag.ContinueOnError)
	gpu := fs.String("gpu", envOr("COLAB_GPU", "T4"), "GPU accelerator")
	session := fs.String("session", envOr("COLAB_VIDEO_SESSION", "video"), "Colab session name")
	modelURL := fs.String("model-url", "", "Override vision GGUF URL")
	mmprojURL := fs.String("mmproj-url", "", "Override vision mmproj GGUF URL")
	whisperModel := fs.String("whisper", "", "Whisper model name (e.g. turbo, medium)")
	lang := fs.String("lang", "", "Output language (e.g. Traditional Chinese, English)")
	outPath := fs.String("o", "", "Output Markdown path (default: output/<name>.transcript.md)")
	oneshot := fs.Bool("oneshot", false, "Stop session on exit")
	drive := fs.Bool("drive", false, "Mount Google Drive cache")
	sshMode := fs.Bool("ssh", false, "Upload video via colab ssh instead of chunked upload")

	valueFlags := map[string]bool{
		"--gpu": true, "--session": true, "--model-url": true,
		"--mmproj-url": true, "--whisper": true, "--lang": true, "-o": true,
	}
	if err := fs.Parse(reorderFlags(args, valueFlags)); err != nil {
		return err
	}
	if err := colab.ValidateGPU(*gpu); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return errors.New("video requires <file|url>")
	}
	src := fs.Arg(0)

	var pubKey string
	if *sshMode {
		var err error
		_, pubKey, err = colab.FindSSHKey("")
		if err != nil {
			return err
		}
	}

	cfg, err := config.Load(config.DefaultPath())
	if err != nil {
		return err
	}

	isURL := strings.HasPrefix(src, "http://") || strings.HasPrefix(src, "https://")
	if !isURL {
		if _, err := os.Stat(src); err != nil {
			return fmt.Errorf("video file not found: %s", src)
		}
	}

	dest := *outPath
	if dest == "" {
		base := "video"
		if !isURL {
			name := filepath.Base(src)
			base = strings.TrimSuffix(name, filepath.Ext(name))
		}
		dest = filepath.Join("output", base+".transcript.md")
	}

	if *oneshot {
		defer func() {
			bar.Newline()
			bar.Info(fmt.Sprintf("Stopping session %s...", *session))
			_ = runner.Stop(*session)
		}()
	}

	if err := runner.EnsureSession(ctx, *session, *gpu, *drive); err != nil {
		return err
	}
	envs := map[string]string{
		"VIDEO_MODEL_URL":  firstNonEmpty(*modelURL, cfg.VideoModelURL),
		"VIDEO_MMPROJ_URL": firstNonEmpty(*mmprojURL, cfg.VideoMMProjURL),
		"WHISPER_MODEL":    firstNonEmpty(*whisperModel, cfg.WhisperModel),
		"VIDEO_LANG":       firstNonEmpty(*lang, cfg.VideoLang),
	}
	if isURL {
		envs["VIDEO_URL"] = src
	} else if *sshMode {
		if err := runner.UploadVideoSSH(ctx, *session, src, pubKey); err != nil {
			return err
		}
	} else {
		if err := runner.UploadVideo(ctx, *session, src, colab.DefaultChunkBytes); err != nil {
			return err
		}
	}

	if err := runner.StreamExec(ctx, *session, envs, remote.VideoPy); err != nil {
		return err
	}
	if err := runner.Download(ctx, *session, "/content/video_transcript.txt", dest); err != nil {
		return err
	}

	bar.Draw(100, "Saved "+dest)
	bar.Newline()
	hint := ""
	if !*oneshot {
		hint = "stop later: colab-ai stop --session " + *session
	}
	bar.OK("Transcript ready: "+dest, hint)
	return nil
}

func runStop(args []string, runner *colab.Runner) error {
	fs := flag.NewFlagSet("stop", flag.ContinueOnError)
	session := fs.String("session", envOr("COLAB_SESSION", "llm"), "Colab session name")
	all := fs.Bool("all", false, "Stop all active Colab sessions")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *all {
		return runner.StopAll()
	}
	return runner.Stop(*session)
}

func runInit(bar *ui.Bar) error {
	path := config.DefaultPath()
	created, err := config.InitFile(path)
	if err != nil {
		return err
	}
	if created {
		bar.OK("Created config: "+path, "fill in ANTHROPIC_BASE_URL and CLOUDFLARE_TUNNEL_TOKEN")
		return nil
	}
	bar.OK("Config already exists: "+path, "")
	return nil
}

// splitKnownFlags separates known flags from trailing/unknown args to forward to claude.
func splitKnownFlags(args []string, valueFlags, boolFlags map[string]bool) (known, rest []string) {
	known = make([]string, 0, len(args))
	rest = []string{}
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			rest = append(rest, args[i+1:]...)
			break
		}
		if !strings.HasPrefix(a, "-") || a == "-" {
			rest = append(rest, a)
			continue
		}
		name := strings.TrimPrefix(strings.TrimPrefix(a, "-"), "-")
		key, _, hasEq := strings.Cut(name, "=")
		if boolFlags[key] {
			known = append(known, a)
			continue
		}
		if valueFlags[key] {
			known = append(known, a)
			if !hasEq && i+1 < len(args) {
				i++
				known = append(known, args[i])
			}
			continue
		}
		rest = append(rest, a)
	}
	return known, rest
}

// reorderFlags moves flags ahead of positional arguments so stdlib flag parses both orders.
func reorderFlags(args []string, valueFlags map[string]bool) []string {
	flags := make([]string, 0, len(args))
	pos := []string{}
	for i := 0; i < len(args); i++ {
		a := args[i]
		if !strings.HasPrefix(a, "-") || a == "-" {
			pos = append(pos, a)
			continue
		}
		flags = append(flags, a)
		if valueFlags[a] && !strings.Contains(a, "=") && i+1 < len(args) {
			i++
			flags = append(flags, args[i])
		}
	}
	return append(flags, pos...)
}

func firstNonEmpty(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

func envOr(k, fallback string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return fallback
}

func isTerminal(f *os.File) bool {
	info, err := f.Stat()
	if err != nil {
		return false
	}
	return (info.Mode() & os.ModeCharDevice) != 0
}
