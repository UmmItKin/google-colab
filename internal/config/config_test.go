package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadAndEnvForClaude(t *testing.T) {
	tmp := t.TempDir()
	confPath := filepath.Join(tmp, "config.env")
	body := `
# comment
ANTHROPIC_BASE_URL="https://colab.example.com/"
ANTHROPIC_MODEL=defiant-fable
CLOUDFLARE_TUNNEL_TOKEN=cf-tok
CLAUDE_CODE_EFFORT_LEVEL=medium
VIDEO_MODEL_URL=https://huggingface.co/foo/bar.gguf
VIDEO_MMPROJ_URL=https://huggingface.co/foo/mmproj.gguf
WHISPER_MODEL=medium
VIDEO_LANG=English
UNKNOWN_SECRET=should-not-leak
`
	if err := os.WriteFile(confPath, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}

	cfg, err := Load(confPath)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	if cfg.BaseURL != "https://colab.example.com" {
		t.Fatalf("BaseURL = %q, want trimmed URL", cfg.BaseURL)
	}
	if err := cfg.ValidateLLM(); err != nil {
		t.Fatalf("ValidateLLM unexpected err: %v", err)
	}
	if err := cfg.ValidateClaude(); err != nil {
		t.Fatalf("ValidateClaude unexpected err: %v", err)
	}

	localCfg := Config{BaseURL: "http://127.0.0.1:18080", Model: "defiant-fable"}
	if err := localCfg.ValidateClaude(); err != nil {
		t.Fatalf("ValidateClaude local http unexpected err: %v", err)
	}

	envList := cfg.EnvForClaude([]string{"PATH=/usr/bin", "ANTHROPIC_API_KEY=leak"})
	envMap := map[string]string{}
	for _, e := range envList {
		k, v, _ := strings.Cut(e, "=")
		envMap[k] = v
	}

	if _, exists := envMap["ANTHROPIC_API_KEY"]; exists {
		t.Fatal("ANTHROPIC_API_KEY must be stripped")
	}
	if _, exists := envMap["CLOUDFLARE_TUNNEL_TOKEN"]; exists {
		t.Fatal("CLOUDFLARE_TUNNEL_TOKEN must not leak to claude env")
	}
	if _, exists := envMap["VIDEO_MODEL_URL"]; exists {
		t.Fatal("VIDEO_MODEL_URL must not leak to claude env")
	}
	if cfg.VideoModelURL != "https://huggingface.co/foo/bar.gguf" || cfg.WhisperModel != "medium" || cfg.VideoLang != "English" {
		t.Fatalf("unexpected video settings: %+v", cfg)
	}
	if _, exists := envMap["UNKNOWN_SECRET"]; exists {
		t.Fatal("unknown keys must not leak")
	}
	if envMap["ANTHROPIC_AUTH_TOKEN"] != "colab" {
		t.Fatalf("default auth token = %q, want colab", envMap["ANTHROPIC_AUTH_TOKEN"])
	}
	if envMap["ANTHROPIC_DEFAULT_HAIKU_MODEL"] != "defiant-fable" {
		t.Fatalf("haiku tier = %q, want defiant-fable", envMap["ANTHROPIC_DEFAULT_HAIKU_MODEL"])
	}
}

func TestInitFileDoesNotOverwrite(t *testing.T) {
	tmp := t.TempDir()
	p := filepath.Join(tmp, "colab-ai", "config.env")

	created, err := InitFile(p)
	if err != nil || !created {
		t.Fatalf("first InitFile = (%v, %v), want (true, nil)", created, err)
	}
	if err := os.WriteFile(p, []byte("CUSTOM=1\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	created, err = InitFile(p)
	if err != nil || created {
		t.Fatalf("second InitFile = (%v, %v), want (false, nil)", created, err)
	}
	data, _ := os.ReadFile(p)
	if string(data) != "CUSTOM=1\n" {
		t.Fatalf("existing file was overwritten: %q", string(data))
	}
}
