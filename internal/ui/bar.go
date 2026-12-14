package ui

import (
	"fmt"
	"io"
	"strings"
)

const (
	cAccent = "\033[38;5;141m"
	cOK     = "\033[38;5;114m"
	cBad    = "\033[38;5;203m"
	cMute   = "\033[38;5;245m"
	cBold   = "\033[1m"
	cReset  = "\033[0m"
)

// Bar renders a colored single-line progress bar and status messages.
type Bar struct {
	Out   io.Writer
	IsTTY bool
}

// Draw updates the progress bar to pct (0..100) with label.
func (b *Bar) Draw(pct int, label string) {
	if pct < 0 {
		pct = 0
	}
	if pct > 100 {
		pct = 100
	}
	const width = 28
	filled := pct * width / 100
	empty := width - filled
	bar := strings.Repeat("█", filled) + strings.Repeat("░", empty)

	color := cAccent
	if pct == 100 {
		color = cOK
	}

	if b.IsTTY {
		fmt.Fprintf(b.Out, "\r\033[2K%s[%s]%s %s%3d%%%s %s", color, bar, cReset, cBold, pct, cReset, label)
		return
	}
	fmt.Fprintf(b.Out, "[%s] %3d%% %s\n", bar, pct, label)
}

// Newline finishes an active TTY progress line.
func (b *Bar) Newline() {
	if b.IsTTY {
		fmt.Fprintln(b.Out)
	}
}

// Info prints an accented status line.
func (b *Bar) Info(msg string) {
	fmt.Fprintf(b.Out, "%s[•]%s %s\n", cAccent, cReset, msg)
}

// OK prints a completion line with an optional muted hint.
func (b *Bar) OK(msg, hint string) {
	if hint != "" {
		fmt.Fprintf(b.Out, "%s[✓]%s %s  %s(%s)%s\n", cOK, cReset, msg, cMute, hint, cReset)
		return
	}
	fmt.Fprintf(b.Out, "%s[✓]%s %s\n", cOK, cReset, msg)
}

// Err prints an error line.
func (b *Bar) Err(w io.Writer, msg string) {
	fmt.Fprintf(w, "\n%s[✗]%s %s\n", cBad, cReset, msg)
}
