package colab

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/UmmItKin/google-colab/internal/ui"
)

const DefaultChunkBytes = 8 * 1024 * 1024

var validGPUs = map[string]bool{
	"T4":   true,
	"L4":   true,
	"G4":   true,
	"H100": true,
	"A100": true,
}

// Runner executes Google Colab CLI commands and streams progress updates.
type Runner struct {
	ColabBin   string
	Bar        *ui.Bar
	Stdin      io.Reader
	Stdout     io.Writer
	Stderr     io.Writer
	HTTPClient *http.Client
	IsTTY      bool
}

// ValidateGPU checks whether gpu is a supported Colab GPU accelerator.
func ValidateGPU(gpu string) error {
	if !validGPUs[gpu] {
		return fmt.Errorf("unsupported GPU %q (expected T4, L4, G4, H100, or A100)", gpu)
	}
	return nil
}

func (r *Runner) bin() string {
	if r.ColabBin != "" {
		return r.ColabBin
	}
	return "colab"
}

func (r *Runner) httpClient() *http.Client {
	if r.HTTPClient != nil {
		return r.HTTPClient
	}
	return &http.Client{Timeout: 5 * time.Second}
}

// CheckHealth probes baseURL/health and returns true on HTTP 200.
func (r *Runner) CheckHealth(ctx context.Context, baseURL string) bool {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(baseURL, "/")+"/health", nil)
	if err != nil {
		return false
	}
	resp, err := r.httpClient().Do(req)
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

// WaitHealth polls baseURL/health up to attempts times (1s apart).
func (r *Runner) WaitHealth(ctx context.Context, baseURL string, attempts int) error {
	for i := 0; i < attempts; i++ {
		if r.CheckHealth(ctx, baseURL) {
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(time.Second):
		}
	}
	return fmt.Errorf("public endpoint %s/health unreachable", strings.TrimRight(baseURL, "/"))
}

// EnsureSession reuses or allocates session on gpu and optionally mounts Google Drive.
func (r *Runner) EnsureSession(ctx context.Context, session, gpu string, useDrive bool) error {
	r.Bar.Draw(5, fmt.Sprintf("Allocating Colab %s session (%s)...", gpu, session))
	_ = exec.CommandContext(ctx, r.bin(), "sessions").Run()

	if err := exec.CommandContext(ctx, r.bin(), "status", "-s", session).Run(); err != nil {
		var out bytes.Buffer
		cmd := exec.CommandContext(ctx, r.bin(), "new", "--gpu", gpu, "-s", session)
		cmd.Stdout = &out
		cmd.Stderr = &out
		if err := cmd.Start(); err != nil {
			return fmt.Errorf("failed to start colab new: %w", err)
		}

		done := make(chan error, 1)
		go func() { done <- cmd.Wait() }()

		secs := 0
		ticker := time.NewTicker(time.Second)
		defer ticker.Stop()

	waitLoop:
		for {
			select {
			case err := <-done:
				if err != nil {
					msg := strings.TrimSpace(out.String())
					if msg == "" {
						return fmt.Errorf("failed to allocate %s: %w", gpu, err)
					}
					return fmt.Errorf("failed to allocate %s: %s", gpu, msg)
				}
				break waitLoop
			case <-ticker.C:
				r.Bar.Draw(5, fmt.Sprintf("Allocating %s session (%ds)...", gpu, secs))
				secs++
			}
		}
	}

	if useDrive {
		check := exec.CommandContext(ctx, r.bin(), "exec", "-s", session)
		check.Stdin = strings.NewReader("import os, sys; sys.exit(0 if os.path.isdir('/content/drive/MyDrive') else 1)\n")
		if err := check.Run(); err != nil {
			if !r.IsTTY {
				return fmt.Errorf("Google Drive not mounted; run: colab drivemount -s %s", session)
			}
			r.Bar.Newline()
			dm := exec.CommandContext(ctx, r.bin(), "drivemount", "-s", session)
			dm.Stdin = r.Stdin
			dm.Stdout = r.Stdout
			dm.Stderr = r.Stderr
			if err := dm.Run(); err != nil {
				return fmt.Errorf("drivemount failed: %w", err)
			}
		}
	}

	r.Bar.Draw(10, "Session ready, bootstrapping VM...")
	return nil
}

// UploadVideo uploads localPath to session, splitting into chunkBytes parts when larger.
func (r *Runner) UploadVideo(ctx context.Context, session, localPath string, chunkBytes int64) error {
	if chunkBytes <= 0 {
		chunkBytes = DefaultChunkBytes
	}
	info, err := os.Stat(localPath)
	if err != nil {
		return fmt.Errorf("video file not found: %s", localPath)
	}
	totalMiB := (info.Size() + 1048575) / 1048576

	if info.Size() <= chunkBytes {
		r.Bar.Draw(12, fmt.Sprintf("Uploading video (%d MiB)...", totalMiB))
		return r.uploadOne(ctx, session, localPath, "/content/input_video")
	}

	f, err := os.Open(localPath)
	if err != nil {
		return err
	}
	defer f.Close()

	tmpDir, err := os.MkdirTemp("", "colab-ai-chunks-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmpDir)

	totalParts := int((info.Size() + chunkBytes - 1) / chunkBytes)
	buf := make([]byte, chunkBytes)
	for idx := 0; idx < totalParts; idx++ {
		n, readErr := io.ReadFull(f, buf)
		if readErr != nil && !errors.Is(readErr, io.EOF) && !errors.Is(readErr, io.ErrUnexpectedEOF) {
			return readErr
		}
		if n == 0 {
			break
		}
		partName := fmt.Sprintf("vid_part_%03d", idx)
		partPath := filepath.Join(tmpDir, partName)
		if err := os.WriteFile(partPath, buf[:n], 0o600); err != nil {
			return err
		}

		pct := 12 + (5 * (idx + 1) / totalParts)
		sentMiB := int64(idx+1) * chunkBytes / 1048576
		if sentMiB > totalMiB {
			sentMiB = totalMiB
		}
		r.Bar.Draw(pct, fmt.Sprintf("Uploading video %d/%d (~%d/%d MiB)...", idx+1, totalParts, sentMiB, totalMiB))
		if err := r.uploadOne(ctx, session, partPath, "/content/"+partName); err != nil {
			return fmt.Errorf("upload chunk %d/%d: %w", idx+1, totalParts, err)
		}
		_ = os.Remove(partPath)
	}
	return nil
}

func (r *Runner) uploadOne(ctx context.Context, session, localPath, remotePath string) error {
	out, err := exec.CommandContext(ctx, r.bin(), "upload", "-s", session, localPath, remotePath).CombinedOutput()
	if err != nil {
		return fmt.Errorf("%s", strings.TrimSpace(string(out)))
	}
	return nil
}

// StreamExec runs script on session via `colab exec` and parses BAR/ERR protocol lines.
func (r *Runner) StreamExec(ctx context.Context, session string, envs map[string]string, script string) error {
	args := []string{"exec", "-s", session, "--timeout", "240"}
	keys := make([]string, 0, len(envs))
	for k, v := range envs {
		if v != "" {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	for _, k := range keys {
		args = append(args, "--env", k+"="+envs[k])
	}

	cmd := exec.CommandContext(ctx, r.bin(), args...)
	cmd.Stdin = strings.NewReader(script)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	var errBuf bytes.Buffer
	cmd.Stderr = &errBuf

	if err := cmd.Start(); err != nil {
		return err
	}

	var remoteErr string
	scanner := bufio.NewScanner(stdout)
	scanner.Buffer(make([]byte, 64*1024), 1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "BAR|") {
			rest := line[4:]
			pctStr, msg, ok := strings.Cut(rest, "|")
			if ok {
				if pct, convErr := strconv.Atoi(pctStr); convErr == nil {
					r.Bar.Draw(pct, msg)
					continue
				}
			}
		}
		if strings.HasPrefix(line, "ERR|") {
			remoteErr = line[4:]
			continue
		}
	}

	waitErr := cmd.Wait()
	if remoteErr != "" {
		return errors.New(remoteErr)
	}
	if waitErr != nil {
		detail := strings.TrimSpace(errBuf.String())
		if detail != "" {
			return fmt.Errorf("remote execution failed: %s", detail)
		}
		return fmt.Errorf("remote execution failed: %w", waitErr)
	}
	return nil
}

// Download fetches remotePath from session into localPath (creating parent dirs).
func (r *Runner) Download(ctx context.Context, session, remotePath, localPath string) error {
	if dir := filepath.Dir(localPath); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	out, err := exec.CommandContext(ctx, r.bin(), "download", "-s", session, remotePath, localPath).CombinedOutput()
	if err != nil {
		return fmt.Errorf("download failed: %s", strings.TrimSpace(string(out)))
	}
	return nil
}

// Stop terminates a named Colab session.
func (r *Runner) Stop(session string) error {
	return exec.Command(r.bin(), "stop", "-s", session).Run()
}

// StopAll terminates all active Colab sessions.
func (r *Runner) StopAll() error {
	cmd := exec.Command(r.bin(), "stop", "--all")
	cmd.Stdout = r.Stdout
	cmd.Stderr = r.Stderr
	return cmd.Run()
}

// FindSSHKey returns the first ed25519 or ecdsa keypair paths found in sshDir (default ~/.ssh).
func FindSSHKey(sshDir string) (privPath, pubPath string, err error) {
	if sshDir == "" {
		home, herr := os.UserHomeDir()
		if herr != nil {
			return "", "", herr
		}
		sshDir = filepath.Join(home, ".ssh")
	}
	for _, pubName := range []string{"id_ed25519.pub", "id_ecdsa.pub"} {
		cand := filepath.Join(sshDir, pubName)
		if _, statErr := os.Stat(cand); statErr == nil {
			priv := strings.TrimSuffix(cand, ".pub")
			if _, pErr := os.Stat(priv); pErr != nil {
				priv = ""
			}
			return priv, cand, nil
		}
	}
	return "", "", errors.New("no ed25519/ecdsa key in ~/.ssh; run: ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519")
}

// UploadVideoSSH streams localPath directly to /content/input_video over `colab ssh`.
func (r *Runner) UploadVideoSSH(ctx context.Context, session, localPath, pubKeyPath string) error {
	info, err := os.Stat(localPath)
	if err != nil {
		return fmt.Errorf("video file not found: %s", localPath)
	}
	totalMiB := (info.Size() + 1048575) / 1048576
	r.Bar.Draw(14, fmt.Sprintf("Streaming video via SSH (%d MiB)...", totalMiB))

	f, err := os.Open(localPath)
	if err != nil {
		return err
	}
	defer f.Close()

	args := []string{"ssh", "-s", session}
	if pubKeyPath != "" {
		args = append(args, "-i", pubKeyPath)
	}
	args = append(args, "--", "cat > /content/input_video")

	cmd := exec.CommandContext(ctx, r.bin(), args...)
	cmd.Stdin = f
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("ssh video upload failed: %s", strings.TrimSpace(out.String()))
	}
	return nil
}

// Tunnel holds a running OpenSSH port-forward process.
type Tunnel struct {
	cmd  *exec.Cmd
	done chan error
}

// Stop terminates the SSH tunnel process and waits for it to exit.
func (t *Tunnel) Stop() {
	if t == nil || t.cmd == nil || t.cmd.Process == nil {
		return
	}
	_ = t.cmd.Process.Kill()
	<-t.done
}

// Wait blocks until the SSH tunnel exits.
func (t *Tunnel) Wait() error {
	if t == nil {
		return nil
	}
	return <-t.done
}

// PingSession refreshes Colab proxy credentials and runs a no-op kernel ping to reset idle timers.
func (r *Runner) PingSession(ctx context.Context, session string) error {
	pctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()

	if err := exec.CommandContext(pctx, r.bin(), "status", "-s", session).Run(); err != nil {
		return fmt.Errorf("session %s is not active: %w", session, err)
	}
	cmd := exec.CommandContext(pctx, r.bin(), "exec", "-s", session)
	cmd.Stdin = strings.NewReader("_ = 1\n")
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("keep-alive ping failed: %w", err)
	}
	return nil
}

// KeepAlive periodically probes baseURL/health (calling reconnect on failure) and pings session until ctx cancels.
func (r *Runner) KeepAlive(ctx context.Context, session, baseURL string, healthEvery, pingEvery time.Duration, reconnect func(context.Context) error) {
	if healthEvery <= 0 {
		healthEvery = 30 * time.Second
	}
	if pingEvery <= 0 {
		pingEvery = 4 * time.Minute
	}
	healthTick := time.NewTicker(healthEvery)
	pingTick := time.NewTicker(pingEvery)
	defer healthTick.Stop()
	defer pingTick.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-healthTick.C:
			if !r.CheckHealth(ctx, baseURL) && reconnect != nil {
				_ = reconnect(ctx)
			}
		case <-pingTick.C:
			_ = r.PingSession(ctx, session)
		}
	}
}

// StartSSHTunnel opens an OpenSSH local port-forward via `colab ssh --proxy-mode` and waits for /health.
func (r *Runner) StartSSHTunnel(ctx context.Context, session string, localPort, remotePort int, privKeyPath, pubKeyPath string) (*Tunnel, error) {
	colabPath, err := exec.LookPath(r.bin())
	if err != nil {
		colabPath = r.bin()
	}

	proxyCmd := fmt.Sprintf("%s ssh --proxy-mode -s %s", shellQuote(colabPath), shellQuote(session))
	if pubKeyPath != "" {
		proxyCmd += " -i " + shellQuote(pubKeyPath)
	}

	args := []string{
		"-N",
		"-L", fmt.Sprintf("127.0.0.1:%d:127.0.0.1:%d", localPort, remotePort),
		"-o", "ProxyCommand=" + proxyCmd,
		"-o", "StrictHostKeyChecking=no",
		"-o", "UserKnownHostsFile=/dev/null",
		"-o", "ControlMaster=no",
		"-o", "ControlPath=none",
		"-o", "ExitOnForwardFailure=yes",
		"-o", "ServerAliveInterval=30",
		"-o", "LogLevel=ERROR",
	}
	if privKeyPath != "" {
		args = append(args, "-i", privKeyPath)
	}
	args = append(args, "root@colab-runtime")

	cmd := exec.CommandContext(ctx, "ssh", args...)
	var errBuf bytes.Buffer
	cmd.Stderr = &errBuf
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("failed to start ssh tunnel: %w", err)
	}

	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()

	localURL := fmt.Sprintf("http://127.0.0.1:%d", localPort)
	for i := 0; i < 20; i++ {
		if r.CheckHealth(ctx, localURL) {
			return &Tunnel{cmd: cmd, done: done}, nil
		}
		select {
		case waitErr := <-done:
			msg := strings.TrimSpace(errBuf.String())
			if msg != "" {
				return nil, fmt.Errorf("ssh tunnel failed: %s", msg)
			}
			return nil, fmt.Errorf("ssh tunnel exited: %w", waitErr)
		case <-ctx.Done():
			_ = cmd.Process.Kill()
			<-done
			return nil, ctx.Err()
		case <-time.After(time.Second):
		}
	}
	_ = cmd.Process.Kill()
	<-done
	return nil, fmt.Errorf("timed out waiting for ssh tunnel on %s", localURL)
}

func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", "'\"'\"'") + "'"
}
