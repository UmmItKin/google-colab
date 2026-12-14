package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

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
