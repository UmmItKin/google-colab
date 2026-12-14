package main

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/UmmItKin/google-colab/internal/colab"
	"github.com/UmmItKin/google-colab/internal/ui"
)

func TestReorderFlags(t *testing.T) {
	vf := map[string]bool{"--gpu": true, "-o": true}
	got := reorderFlags([]string{"demo.mp4", "--gpu", "L4", "--oneshot", "-o", "out.md"}, vf)
	want := []string{"--gpu", "L4", "--oneshot", "-o", "out.md", "demo.mp4"}
	if strings.Join(got, " ") != strings.Join(want, " ") {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestSplitKnownFlagsAndLLMResumeForwarding(t *testing.T) {
	vf := map[string]bool{"gpu": true, "session": true, "model-url": true, "ctx": true}
	bf := map[string]bool{"oneshot": true, "drive": true}
	known, rest := splitKnownFlags([]string{"--resume", "abc", "--gpu", "L4", "--oneshot"}, vf, bf)
	if strings.Join(known, " ") != "--gpu L4 --oneshot" {
		t.Fatalf("known = %v", known)
	}
	if strings.Join(rest, " ") != "--resume abc" {
		t.Fatalf("rest = %v", rest)
	}

	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	logFile := filepath.Join(tmp, "events")
	if err := os.WriteFile(filepath.Join(binDir, "claude"), []byte("#!/usr/bin/env bash\necho \"CLAUDE:$*\" >> \""+logFile+"\"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(binDir, "colab"), []byte("#!/usr/bin/env bash\necho \"COLAB:$*\" >> \""+logFile+"\"\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	confPath := filepath.Join(tmp, "config.env")
	confBody := "ANTHROPIC_BASE_URL=" + srv.URL + "\nANTHROPIC_MODEL=defiant-fable\nCLOUDFLARE_TUNNEL_TOKEN=tok\n"
	if err := os.WriteFile(confPath, []byte(confBody), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("COLAB_AI_CONFIG", confPath)
	t.Setenv("PATH", binDir+":"+os.Getenv("PATH"))

	var out bytes.Buffer
	bar := &ui.Bar{Out: &out, IsTTY: false}
	runner := &colab.Runner{ColabBin: filepath.Join(binDir, "colab"), Bar: bar, HTTPClient: srv.Client(), Stdout: &out, Stderr: &out}

	if err := dispatch(context.Background(), []string{"llm", "--resume", "--gpu", "L4", "--oneshot"}, runner, bar); err != nil {
		t.Fatalf("dispatch llm --oneshot --resume failed: %v", err)
	}
	evBytes, _ := os.ReadFile(logFile)
	ev := string(evBytes)
	if !strings.Contains(ev, "CLAUDE:--resume") || !strings.Contains(ev, "COLAB:stop -s llm") {
		t.Fatalf("unexpected events:\n%s", ev)
	}
}

func TestDispatchVideoDefaultsToOutputDir(t *testing.T) {
	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "bin")
	workDir := filepath.Join(tmp, "work")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(workDir, 0o755); err != nil {
		t.Fatal(err)
	}

	colabBin := filepath.Join(binDir, "colab")
	stub := `#!/usr/bin/env bash
echo "ARGS:$*" >> "` + filepath.Join(tmp, "events") + `"
case $1 in
  sessions|new|upload) exit 0 ;;
  status) exit 1 ;;
  exec) cat >/dev/null; echo "BAR|99|OK"; exit 0 ;;
  download) echo "# Transcript" > "$5"; exit 0 ;;
  stop) echo "STOPPED:$*" >> "` + filepath.Join(tmp, "events") + `"; exit 0 ;;
esac
`
	if err := os.WriteFile(colabBin, []byte(stub), 0o755); err != nil {
		t.Fatal(err)
	}
	videoFile := filepath.Join(workDir, "sample.mkv")
	if err := os.WriteFile(videoFile, []byte("vid"), 0o600); err != nil {
		t.Fatal(err)
	}

	origWD, _ := os.Getwd()
	if err := os.Chdir(workDir); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(origWD) })
	t.Setenv("COLAB_AI_CONFIG", filepath.Join(tmp, "missing.env"))

	var out bytes.Buffer
	bar := &ui.Bar{Out: &out, IsTTY: false}
	runner := &colab.Runner{ColabBin: colabBin, Bar: bar, Stdout: &out, Stderr: &out}

	err := dispatch(context.Background(), []string{"video", "sample.mkv", "--gpu", "L4", "--whisper", "medium", "--lang", "English", "--oneshot"}, runner, bar)
	if err != nil {
		t.Fatalf("dispatch video failed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(workDir, "output", "sample.transcript.md")); err != nil {
		t.Fatalf("expected output/sample.transcript.md: %v", err)
	}
	ev, _ := os.ReadFile(filepath.Join(tmp, "events"))
	for _, want := range []string{"STOPPED:stop -s video", "WHISPER_MODEL=medium", "VIDEO_LANG=English"} {
		if !strings.Contains(string(ev), want) {
			t.Fatalf("expected %q in events, got %q", want, string(ev))
		}
	}
}

func TestDispatchLLMSSHRequiresEd25519Key(t *testing.T) {
	tmp := t.TempDir()
	sshDir := filepath.Join(tmp, ".ssh")
	if err := os.MkdirAll(sshDir, 0o700); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(sshDir, "id_rsa"), []byte("priv"), 0o600)
	_ = os.WriteFile(filepath.Join(sshDir, "id_rsa.pub"), []byte("ssh-rsa AAAA"), 0o644)
	t.Setenv("HOME", tmp)

	eventsFile := filepath.Join(tmp, "events")
	colabBin := filepath.Join(tmp, "colab")
	_ = os.WriteFile(colabBin, []byte("#!/usr/bin/env bash\necho \"$*\" >> \""+eventsFile+"\"\n"), 0o755)

	var out bytes.Buffer
	bar := &ui.Bar{Out: &out, IsTTY: false}
	runner := &colab.Runner{ColabBin: colabBin, Bar: bar, Stdout: &out, Stderr: &out}

	err := dispatch(context.Background(), []string{"llm", "--ssh", "--oneshot"}, runner, bar)
	if err == nil || !strings.Contains(err.Error(), "id_ed25519") {
		t.Fatalf("expected id_ed25519 guidance error, got %v", err)
	}
	if _, statErr := os.Stat(eventsFile); !os.IsNotExist(statErr) {
		t.Fatalf("expected fail-fast before calling colab")
	}
}

func TestDispatchLLMSSHResumeOneshot(t *testing.T) {
	tmp := t.TempDir()
	sshDir := filepath.Join(tmp, ".ssh")
	binDir := filepath.Join(tmp, "bin")
	if err := os.MkdirAll(sshDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(sshDir, "id_ed25519"), []byte("priv"), 0o600)
	_ = os.WriteFile(filepath.Join(sshDir, "id_ed25519.pub"), []byte("ssh-ed25519 AAAA"), 0o644)
	t.Setenv("HOME", tmp)
	t.Setenv("COLAB_AI_CONFIG", filepath.Join(tmp, "missing.env"))
	t.Setenv("PATH", binDir+":"+os.Getenv("PATH"))

	sshReady := filepath.Join(tmp, "ssh_ready")
	eventsFile := filepath.Join(tmp, "events")

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if _, err := os.Stat(sshReady); err != nil {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	u, _ := url.Parse(srv.URL)
	port, _ := strconv.Atoi(u.Port())
	origPort := sshLocalPort
	sshLocalPort = port
	t.Cleanup(func() { sshLocalPort = origPort })

	_ = os.WriteFile(filepath.Join(binDir, "ssh"), []byte("#!/usr/bin/env bash\necho \"SSH:$*\" >> \""+eventsFile+"\"\ntouch \""+sshReady+"\"\nsleep 10\n"), 0o755)
	_ = os.WriteFile(filepath.Join(binDir, "claude"), []byte("#!/usr/bin/env bash\necho \"CLAUDE:$ANTHROPIC_BASE_URL|$*\" >> \""+eventsFile+"\"\n"), 0o755)
	colabStub := `#!/usr/bin/env bash
echo "COLAB:$*" >> "` + eventsFile + `"
case $1 in
  sessions|new|stop) exit 0 ;;
  status) exit 1 ;;
  exec) cat >/dev/null; echo "BAR|99|OK"; exit 0 ;;
esac
`
	_ = os.WriteFile(filepath.Join(binDir, "colab"), []byte(colabStub), 0o755)

	var out bytes.Buffer
	bar := &ui.Bar{Out: &out, IsTTY: false}
	runner := &colab.Runner{ColabBin: filepath.Join(binDir, "colab"), Bar: bar, HTTPClient: srv.Client(), Stdout: &out, Stderr: &out}

	if err := dispatch(context.Background(), []string{"llm", "--resume", "--ssh", "--gpu", "T4", "--oneshot"}, runner, bar); err != nil {
		t.Fatalf("dispatch llm --ssh failed: %v", err)
	}
	evBytes, _ := os.ReadFile(eventsFile)
	ev := string(evBytes)
	for _, want := range []string{
		"SSH_MODE=1",
		"SSH:-N -L 127.0.0.1:",
		"CLAUDE:" + srv.URL + "|--resume",
		"COLAB:stop -s llm",
	} {
		if !strings.Contains(ev, want) {
			t.Fatalf("expected %q in events:\n%s", want, ev)
		}
	}
	if strings.Contains(ev, "CLOUDFLARE_TUNNEL_TOKEN") {
		t.Fatalf("did not expect CLOUDFLARE_TUNNEL_TOKEN in ssh mode:\n%s", ev)
	}
}

func TestDispatchLLMKeepAliveOneshot(t *testing.T) {
	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	eventsFile := filepath.Join(tmp, "events")
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	confPath := filepath.Join(tmp, "config.env")
	if err := os.WriteFile(confPath, []byte("ANTHROPIC_BASE_URL="+srv.URL+"\nANTHROPIC_MODEL=defiant-fable\nCLOUDFLARE_TUNNEL_TOKEN=tok\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("COLAB_AI_CONFIG", confPath)
	t.Setenv("PATH", binDir+":"+os.Getenv("PATH"))

	origHealth, origPing := keepAliveHealthInterval, keepAlivePingInterval
	keepAliveHealthInterval = 20 * time.Millisecond
	keepAlivePingInterval = 20 * time.Millisecond
	t.Cleanup(func() {
		keepAliveHealthInterval = origHealth
		keepAlivePingInterval = origPing
	})

	_ = os.WriteFile(filepath.Join(binDir, "claude"), []byte("#!/usr/bin/env bash\nsleep 0.15\necho \"CLAUDE:$*\" >> \""+eventsFile+"\"\n"), 0o755)
	colabStub := `#!/usr/bin/env bash
echo "COLAB:$*" >> "` + eventsFile + `"
if [ "$1" = "exec" ]; then cat >> "` + eventsFile + `"; fi
exit 0
`
	_ = os.WriteFile(filepath.Join(binDir, "colab"), []byte(colabStub), 0o755)

	var out bytes.Buffer
	bar := &ui.Bar{Out: &out, IsTTY: false}
	runner := &colab.Runner{ColabBin: filepath.Join(binDir, "colab"), Bar: bar, HTTPClient: srv.Client(), Stdout: &out, Stderr: &out}

	if err := dispatch(context.Background(), []string{"llm", "--keep-alive", "--oneshot", "--resume"}, runner, bar); err != nil {
		t.Fatalf("dispatch llm --keep-alive failed: %v", err)
	}
	evBytes, _ := os.ReadFile(eventsFile)
	ev := string(evBytes)
	for _, want := range []string{"COLAB:status -s llm", "_ = 1", "CLAUDE:--resume", "COLAB:stop -s llm"} {
		if !strings.Contains(ev, want) {
			t.Fatalf("expected %q in events:\n%s", want, ev)
		}
	}
}
