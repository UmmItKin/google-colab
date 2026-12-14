# colab-ai

Single-binary Go CLI (with embedded Python scripts via `//go:embed`) to run `llama-server` on Google Colab for Claude Code / WebUI, or transcribe videos with Whisper + Vision OCR.

> Detailed Traditional Chinese notes, hardware benchmarks, and full debugging guide: [seeme.md](./seeme.md)

## Prerequisites

- [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) (`uv tool install google-colab-cli`), signed in (`colab sessions`)
- [Claude Code](https://code.claude.com) (`claude` on `$PATH`, for `colab-ai claude`)
- A Cloudflare Zero Trust Tunnel pointing to `http://127.0.0.1:18080` (for `colab-ai llm`)

## Install

```bash
go install github.com/UmmItKin/google-colab/cmd/colab-ai@latest
```

Or build from source:

```bash
go build -o ~/.local/bin/colab-ai ./cmd/colab-ai
```

## Setup

Create `~/.config/colab-ai/config.env` (`0600`):

```bash
colab-ai init
```

Edit `~/.config/colab-ai/config.env` (see [config.env.example](./config.env.example)):
- `ANTHROPIC_BASE_URL`: your tunnel URL (e.g. `https://colab.example.com`, no `/v1`)
- `CLOUDFLARE_TUNNEL_TOKEN`: Cloudflare Tunnel token (runs inside the Colab VM only)
- `ANTHROPIC_AUTH_TOKEN`: optional shared API key passed to `llama-server --api-key`
- `CLAUDE_CODE_EFFORT_LEVEL`: `medium` (required by `plusIQ` templates)
- Optional overrides: `LLM_MODEL_URL`, `LLM_CTX`, `VIDEO_MODEL_URL`, `VIDEO_MMPROJ_URL`, `WHISPER_MODEL`, `VIDEO_LANG`

Cloudflare Zero Trust -> Public Hostname:
- Service URL: `http://127.0.0.1:18080` (must be `http://`, not `https://`; avoids Colab's port `8080`)
- Disable chunked encoding: OFF (do not attach an interactive Access login wall)

## Usage

```bash
# 1. Start LLM + tunnel (session: llm) and attach Claude Code
colab-ai llm                     # default T4; supports --gpu L4 / A100, --model-url, --ctx
colab-ai claude
colab-ai llm --gpu L4 --oneshot  # start -> claude -> stop on exit
colab-ai llm --ssh --oneshot     # SSH port-forward to 127.0.0.1:18080 (no Cloudflare; needs ~/.ssh/id_ed25519)
colab-ai llm --ssh --keep-alive --oneshot  # also ping Colab kernel and auto-reconnect SSH tunnel on drop

# 2. Video transcription + on-screen OCR to ./output/<name>.transcript.md (session: video)
colab-ai video ./demo.mp4 --gpu L4 --oneshot
colab-ai video ./demo.mp4 --ssh --gpu L4 --oneshot  # stream video via colab ssh
colab-ai video ./demo.mp4 --whisper medium --lang English --oneshot
colab-ai video "https://example.com/video-url" --oneshot

# 3. Stop VMs
colab-ai stop                    # stops 'llm'
colab-ai stop --session video
colab-ai stop --all
```

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `502 Bad Gateway` | `cloudflared` running locally or wrong Service URL | Run `cloudflared` only via `colab-ai llm`; set Service URL to `http://127.0.0.1:18080` |
| `400 reasoning_effort "high"` | Template only accepts `low` / `medium` / `xhigh` | Keep `CLAUDE_CODE_EFFORT_LEVEL=medium` in `config.env` |
| `HTTP 503` on `L4` / `A100` | Temporary Colab capacity limit | Retry or use `--gpu T4` |
| `drivemount` connection lost | Upstream `google-colab-cli` websocket drop | Omit `--drive` or mount Drive in browser via `colab url` |
