package colab

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/UmmItKin/google-colab/internal/ui"
)

func writeStubColab(t *testing.T, dir, logFile string) string {
	t.Helper()
	bin := filepath.Join(dir, "colab")
	script := `#!/usr/bin/env bash
echo "COLAB:$*" >> "` + logFile + `"
case $1 in
  sessions|new|upload) exit 0 ;;
  status) exit 1 ;;
  exec)
    cat >/dev/null
    echo "BAR|50|Working"
    echo "BAR|99|Finishing"
    exit 0
    ;;
  download)
    echo "# Transcript" > "$5"
    exit 0
    ;;
  stop) exit 0 ;;
esac
`
	if err := os.WriteFile(bin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return bin
}

func TestValidateGPU(t *testing.T) {
	for _, good := range []string{"T4", "L4", "G4", "H100", "A100"} {
		if err := ValidateGPU(good); err != nil {
			t.Fatalf("ValidateGPU(%s) unexpected error: %v", good, err)
		}
	}
	if err := ValidateGPU("RTX4090"); err == nil {
		t.Fatal("expected error for invalid GPU")
	}
}

func TestChunkedUploadAndStreamExec(t *testing.T) {
	tmp := t.TempDir()
	logFile := filepath.Join(tmp, "events.log")
	colabBin := writeStubColab(t, tmp, logFile)

	videoFile := filepath.Join(tmp, "clip.webm")
	if err := os.WriteFile(videoFile, bytes.Repeat([]byte("a"), 25), 0o600); err != nil {
		t.Fatal(err)
	}

	var out bytes.Buffer
	r := &Runner{
		ColabBin: colabBin,
		Bar:      &ui.Bar{Out: &out, IsTTY: false},
		Stdout:   &out,
		Stderr:   &out,
	}

	ctx := context.Background()
	if err := r.EnsureSession(ctx, "video", "L4", false); err != nil {
		t.Fatalf("EnsureSession: %v", err)
	}
	if err := r.UploadVideo(ctx, "video", videoFile, 10); err != nil {
		t.Fatalf("UploadVideo: %v", err)
	}
	if err := r.StreamExec(ctx, "video", map[string]string{"VIDEO_URL": "https://x"}, "print(1)"); err != nil {
		t.Fatalf("StreamExec: %v", err)
	}

	outMD := filepath.Join(tmp, "output", "clip.transcript.md")
	if err := r.Download(ctx, "video", "/content/video_transcript.txt", outMD); err != nil {
		t.Fatalf("Download: %v", err)
	}

	eventsBytes, _ := os.ReadFile(logFile)
	events := string(eventsBytes)
	for _, want := range []string{
		"COLAB:new --gpu L4 -s video",
		"vid_part_000",
		"vid_part_001",
		"vid_part_002",
		"--env VIDEO_URL=https://x",
	} {
		if !strings.Contains(events, want) {
			t.Fatalf("missing %q in events:\n%s", want, events)
		}
	}
	if _, err := os.Stat(outMD); err != nil {
		t.Fatalf("expected downloaded file at %s: %v", outMD, err)
	}
}

func TestStreamExecRemoteError(t *testing.T) {
	tmp := t.TempDir()
	bin := filepath.Join(tmp, "colab")
	script := "#!/usr/bin/env bash\ncat >/dev/null\necho 'ERR|boom'\nexit 1\n"
	if err := os.WriteFile(bin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	var out bytes.Buffer
	r := &Runner{ColabBin: bin, Bar: &ui.Bar{Out: &out, IsTTY: false}}
	err := r.StreamExec(context.Background(), "llm", nil, "fail")
	if err == nil || !strings.Contains(err.Error(), "boom") {
		t.Fatalf("got err=%v, want boom", err)
	}
}

func TestWaitHealth(t *testing.T) {
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if calls < 2 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	r := &Runner{HTTPClient: srv.Client()}
	if err := r.WaitHealth(context.Background(), srv.URL, 3); err != nil {
		t.Fatalf("WaitHealth failed: %v", err)
	}
}

func TestFindSSHKeyRejectsRSAOnly(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "id_rsa.pub"), []byte("ssh-rsa AAAA"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := FindSSHKey(dir); err == nil {
		t.Fatal("expected error when only id_rsa.pub exists")
	}

	if err := os.WriteFile(filepath.Join(dir, "id_ed25519"), []byte("priv"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "id_ed25519.pub"), []byte("ssh-ed25519 AAAA"), 0o644); err != nil {
		t.Fatal(err)
	}
	priv, pub, err := FindSSHKey(dir)
	if err != nil {
		t.Fatalf("FindSSHKey unexpected error: %v", err)
	}
	if !strings.HasSuffix(priv, "id_ed25519") || !strings.HasSuffix(pub, "id_ed25519.pub") {
		t.Fatalf("got (%q, %q)", priv, pub)
	}
}

func TestUploadVideoSSH(t *testing.T) {
	tmp := t.TempDir()
	uploaded := filepath.Join(tmp, "remote_video")
	colabBin := filepath.Join(tmp, "colab")
	script := "#!/usr/bin/env bash\ncat > \"" + uploaded + "\"\n"
	if err := os.WriteFile(colabBin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	src := filepath.Join(tmp, "in.mp4")
	if err := os.WriteFile(src, []byte("video-bytes"), 0o600); err != nil {
		t.Fatal(err)
	}

	var out bytes.Buffer
	r := &Runner{ColabBin: colabBin, Bar: &ui.Bar{Out: &out, IsTTY: false}}
	if err := r.UploadVideoSSH(context.Background(), "video", src, ""); err != nil {
		t.Fatalf("UploadVideoSSH failed: %v", err)
	}
	got, _ := os.ReadFile(uploaded)
	if string(got) != "video-bytes" {
		t.Fatalf("uploaded = %q, want video-bytes", string(got))
	}
}

func TestKeepAlivePingsAndReconnects(t *testing.T) {
	tmp := t.TempDir()
	logFile := filepath.Join(tmp, "events")
	colabBin := filepath.Join(tmp, "colab")
	stub := `#!/usr/bin/env bash
echo "COLAB:$*" >> "` + logFile + `"
if [ "$1" = "exec" ]; then cat >> "` + logFile + `"; fi
`
	if err := os.WriteFile(colabBin, []byte(stub), 0o755); err != nil {
		t.Fatal(err)
	}

	var healthy atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !healthy.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	var out bytes.Buffer
	r := &Runner{ColabBin: colabBin, Bar: &ui.Bar{Out: &out, IsTTY: false}, HTTPClient: srv.Client()}

	ctx, cancel := context.WithCancel(context.Background())
	var reconnects atomic.Int32
	done := make(chan struct{})
	go func() {
		defer close(done)
		r.KeepAlive(ctx, "llm", srv.URL, 15*time.Millisecond, 15*time.Millisecond, func(context.Context) error {
			reconnects.Add(1)
			healthy.Store(true)
			return nil
		})
	}()

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		ev, _ := os.ReadFile(logFile)
		if reconnects.Load() >= 1 && strings.Contains(string(ev), "COLAB:status -s llm") && strings.Contains(string(ev), "_ = 1") {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	cancel()
	<-done

	ev, _ := os.ReadFile(logFile)
	if reconnects.Load() < 1 {
		t.Fatalf("expected reconnect when /health failed")
	}
	if !strings.Contains(string(ev), "COLAB:status -s llm") || !strings.Contains(string(ev), "COLAB:exec -s llm") {
		t.Fatalf("expected status and exec pings, got:\n%s", string(ev))
	}
}
