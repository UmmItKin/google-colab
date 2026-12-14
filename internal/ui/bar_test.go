package ui

import (
	"bytes"
	"strings"
	"testing"
)

func TestDrawNonTTYAndClamp(t *testing.T) {
	var buf bytes.Buffer
	b := &Bar{Out: &buf, IsTTY: false}

	b.Draw(-5, "Start")
	b.Draw(120, "Done")

	out := buf.String()
	if !strings.Contains(out, "[░░░░░░░░░░░░░░░░░░░░░░░░░░░░]   0% Start\n") {
		t.Fatalf("unexpected 0%% output: %q", out)
	}
	if !strings.Contains(out, "[████████████████████████████] 100% Done\n") {
		t.Fatalf("unexpected 100%% output: %q", out)
	}
}
