package config

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const Template = `# colab-ai configuration
# Set your Cloudflare Tunnel URL (no trailing /v1) and token.
ANTHROPIC_BASE_URL=https://colab.example.com
ANTHROPIC_AUTH_TOKEN=
CLOUDFLARE_TUNNEL_TOKEN=
ANTHROPIC_MODEL=defiant-fable
CLAUDE_CODE_EFFORT_LEVEL=medium
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
DISABLE_TELEMETRY=1
CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
API_TIMEOUT_MS=3000000

# Optional: override default GGUF / Whisper models and transcript language
# LLM_MODEL_URL=https://huggingface.co/.../model.gguf
# LLM_CTX=65536
# VIDEO_MODEL_URL=https://huggingface.co/.../vision-model.gguf
# VIDEO_MMPROJ_URL=https://huggingface.co/.../mmproj-F16.gguf
# WHISPER_MODEL=turbo
# VIDEO_LANG=Traditional Chinese (繁體中文)
`

var allowedClaudeKeys = map[string]bool{
	"ANTHROPIC_BASE_URL":                       true,
	"ANTHROPIC_AUTH_TOKEN":                     true,
	"ANTHROPIC_MODEL":                          true,
	"ANTHROPIC_DEFAULT_OPUS_MODEL":             true,
	"ANTHROPIC_DEFAULT_SONNET_MODEL":           true,
	"ANTHROPIC_DEFAULT_HAIKU_MODEL":            true,
	"CLAUDE_CODE_SUBAGENT_MODEL":               true,
	"CLAUDE_CODE_EFFORT_LEVEL":                 true,
	"CLAUDE_CODE_AUTO_COMPACT_WINDOW":          true,
	"CLAUDE_CODE_MAX_CONTEXT_TOKENS":           true,
	"CLAUDE_CODE_SIMPLE_SYSTEM_PROMPT":         true,
	"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": true,
	"CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS":   true,
	"API_TIMEOUT_MS":                           true,
	"DISABLE_TELEMETRY":                        true,
}

// Config holds parsed colab-ai settings loaded from config.env and environment variables.
type Config struct {
	Path            string
	BaseURL         string
	AuthToken       string
	Model           string
	CloudflareToken string
	LLMModelURL     string
	LLMCtx          string
	VideoModelURL   string
	VideoMMProjURL  string
	WhisperModel    string
	VideoLang       string
	Vars            map[string]string
}

// DefaultPath returns the user's configuration file path.
func DefaultPath() string {
	if p := os.Getenv("COLAB_AI_CONFIG"); p != "" {
		return p
	}
	base := os.Getenv("XDG_CONFIG_HOME")
	if base == "" {
		home, _ := os.UserHomeDir()
		base = filepath.Join(home, ".config")
	}
	return filepath.Join(base, "colab-ai", "config.env")
}

// Load reads settings from path (if readable) and applies environment overrides.
func Load(path string) (Config, error) {
	cfg := Config{
		Path: path,
		Vars: map[string]string{},
	}

	f, err := os.Open(path)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return cfg, err
	}
	if err == nil {
		defer f.Close()
		scanner := bufio.NewScanner(f)
		for scanner.Scan() {
			line := strings.TrimSuffix(scanner.Text(), "\r")
			trimmed := strings.TrimSpace(line)
			if trimmed == "" || strings.HasPrefix(trimmed, "#") {
				continue
			}
			k, v, ok := strings.Cut(line, "=")
			if !ok {
				continue
			}
			k = strings.TrimSpace(k)
			if len(v) >= 2 && strings.HasPrefix(v, `"`) && strings.HasSuffix(v, `"`) {
				v = v[1 : len(v)-1]
			}
			cfg.set(k, v)
		}
		if err := scanner.Err(); err != nil {
			return cfg, err
		}
	}

	for _, k := range []string{
		"ANTHROPIC_BASE_URL",
		"ANTHROPIC_AUTH_TOKEN",
		"ANTHROPIC_MODEL",
		"CLOUDFLARE_TUNNEL_TOKEN",
		"CLAUDE_CODE_EFFORT_LEVEL",
		"LLM_MODEL_URL",
		"LLM_CTX",
		"VIDEO_MODEL_URL",
		"VIDEO_MMPROJ_URL",
		"WHISPER_MODEL",
		"VIDEO_LANG",
	} {
		if v := os.Getenv(k); v != "" {
			cfg.set(k, v)
		}
	}
	return cfg, nil
}

func (c *Config) set(k, v string) {
	switch k {
	case "ANTHROPIC_BASE_URL":
		c.BaseURL = strings.TrimRight(v, "/")
		if c.BaseURL != "" {
			c.Vars[k] = c.BaseURL
		}
	case "ANTHROPIC_AUTH_TOKEN":
		c.AuthToken = v
		if v != "" {
			c.Vars[k] = v
		}
	case "ANTHROPIC_MODEL":
		c.Model = v
		if v != "" {
			c.Vars[k] = v
		}
	case "CLOUDFLARE_TUNNEL_TOKEN":
		c.CloudflareToken = v
	case "LLM_MODEL_URL":
		c.LLMModelURL = v
	case "LLM_CTX":
		c.LLMCtx = v
	case "VIDEO_MODEL_URL":
		c.VideoModelURL = v
	case "VIDEO_MMPROJ_URL":
		c.VideoMMProjURL = v
	case "WHISPER_MODEL":
		c.WhisperModel = v
	case "VIDEO_LANG":
		c.VideoLang = v
	default:
		if allowedClaudeKeys[k] && v != "" {
			c.Vars[k] = v
		}
	}
}

// IsSupportedBaseURL returns true for https:// URLs and local loopback http:// URLs.
func IsSupportedBaseURL(u string) bool {
	if strings.HasPrefix(u, "https://") && len(u) > len("https://") {
		return true
	}
	return strings.HasPrefix(u, "http://127.0.0.1") || strings.HasPrefix(u, "http://localhost")
}

// ValidateLLM ensures settings required to provision the LLM server and tunnel exist.
func (c Config) ValidateLLM() error {
	if !strings.HasPrefix(c.BaseURL, "https://") || len(c.BaseURL) <= len("https://") {
		return fmt.Errorf("ANTHROPIC_BASE_URL must start with https:// (%s)", c.Path)
	}
	if c.CloudflareToken == "" {
		return fmt.Errorf("CLOUDFLARE_TUNNEL_TOKEN is empty (%s)", c.Path)
	}
	return nil
}

// ValidateClaude ensures settings required to launch Claude Code exist.
func (c Config) ValidateClaude() error {
	if !IsSupportedBaseURL(c.BaseURL) {
		return fmt.Errorf("ANTHROPIC_BASE_URL must start with https:// or http://127.0.0.1 (%s)", c.Path)
	}
	if c.Model == "" {
		return fmt.Errorf("ANTHROPIC_MODEL is empty (%s)", c.Path)
	}
	return nil
}

// EnvForClaude merges baseEnv with Anthropic/Claude overrides and strips ANTHROPIC_API_KEY.
func (c Config) EnvForClaude(baseEnv []string) []string {
	merged := map[string]string{}
	for _, entry := range baseEnv {
		k, v, ok := strings.Cut(entry, "=")
		if !ok || k == "ANTHROPIC_API_KEY" {
			continue
		}
		merged[k] = v
	}

	for k, v := range c.Vars {
		merged[k] = v
	}
	if merged["ANTHROPIC_AUTH_TOKEN"] == "" {
		merged["ANTHROPIC_AUTH_TOKEN"] = "colab"
	}
	for _, tier := range []string{
		"ANTHROPIC_DEFAULT_OPUS_MODEL",
		"ANTHROPIC_DEFAULT_SONNET_MODEL",
		"ANTHROPIC_DEFAULT_HAIKU_MODEL",
		"CLAUDE_CODE_SUBAGENT_MODEL",
	} {
		if merged[tier] == "" {
			merged[tier] = c.Model
		}
	}

	out := make([]string, 0, len(merged))
	for k, v := range merged {
		out = append(out, k+"="+v)
	}
	return out
}

// InitFile creates path with 0600 permissions if it does not already exist.
func InitFile(path string) (bool, error) {
	if _, err := os.Stat(path); err == nil {
		return false, nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return false, err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return false, err
	}
	if err := os.WriteFile(path, []byte(Template), 0o600); err != nil {
		return false, err
	}
	return true, nil
}
