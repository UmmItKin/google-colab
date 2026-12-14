# colab-ai（Claude Code × Google Colab）

單一 Go CLI 執行檔（透過 `//go:embed` 內嵌遠端 Python 腳本），用來在 Google Colab GPU 上一鍵啟動本地模型給 Claude Code / WebUI 使用，以及把影片轉成含畫面 OCR 的繁體中文逐字稿。

## 架構

```text
文字模型 / Claude Code 模式（colab-ai llm + colab-ai claude）:
本機終端: colab-ai claude
   │  (Anthropic Messages API: /v1/messages)
   ▼
https://colab.example.com  (Cloudflare Zero Trust Tunnel)
   │  (cloudflared 僅跑在 Colab VM 內)
   ▼
Colab VM (session: llm): http://127.0.0.1:18080  (llama-server, --jinja, -c 65536)

影片轉逐字稿模式（colab-ai video）:
本機終端: colab-ai video <file|url>
   │  (大於 8 MiB 自動分片上傳)
   ▼
Colab VM (session: video): openai-whisper (turbo) → ffmpeg 抽影格 → 視覺 llama-server OCR
   │
   ▼
本機輸出: ./output/<檔名>.transcript.md
```

- **Go 端（`cmd/colab-ai/`、`internal/`）**：設定讀取、分片上傳、彩色進度條、`/health` 檢查與 `claude` 啟動器（零外部 Go 依賴）。
- **Python 端（`internal/remote/`）**：`serve.py` 與 `video.py`，編譯時直接嵌入 Go 二進位檔。

---

## 安裝與前置需求

- 已安裝並登入 [Google Colab CLI](https://github.com/googlecolab/google-colab-cli)（`uv tool install google-colab-cli`，可用 `colab sessions` 驗證）
- 已安裝 [Claude Code](https://code.claude.com)（`claude` 在 `$PATH` 內）
- 一組 Cloudflare Zero Trust Tunnel（僅 `colab-ai llm` 需要）

```bash
# 從 GitHub 安裝
go install github.com/UmmItKin/google-colab/cmd/colab-ai@latest

# 或於本機專案目錄編譯
go build -o ~/.local/bin/colab-ai ./cmd/colab-ai
```

---

## 1. 本機設定

執行 `colab-ai init` 建立 `~/.config/colab-ai/config.env`（權限 `0600`，支援以 `COLAB_AI_CONFIG` 覆寫路徑），完整範例見 [config.env.example](./config.env.example)：

```ini
# 不要在結尾加 /v1（Claude Code 會自動接 /v1/messages）
ANTHROPIC_BASE_URL=https://colab.example.com
ANTHROPIC_AUTH_TOKEN=
CLOUDFLARE_TUNNEL_TOKEN=
ANTHROPIC_MODEL=defiant-fable
# DavidAU plusIQ 模板只支援 low / medium / xhigh，不能用 Claude Code 預設的 high
CLAUDE_CODE_EFFORT_LEVEL=medium
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
DISABLE_TELEMETRY=1
CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
API_TIMEOUT_MS=3000000
```

重點說明：
- `colab-ai claude` 會自動把 `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL` 與 `CLAUDE_CODE_SUBAGENT_MODEL` 全部映射到 `ANTHROPIC_MODEL`，避免 `~/.claude/settings.json` 送出 `haiku`/`opus` 造成伺服器找不到模型；同時會 `unset ANTHROPIC_API_KEY`。
- 不要設定小於 `100k` 的 `CLAUDE_CODE_AUTO_COMPACT_WINDOW`（Claude Code 會強制當成 `100k` 並跳警告）。
- `ANTHROPIC_AUTH_TOKEN` 會同時作為 `llama-server --api-key` 密碼（未設定時 `colab-ai claude` 預設送 `colab`，不啟用伺服器驗證）。

---

## 2. Cloudflare Zero Trust Tunnel 設定

到 **Cloudflare Zero Trust Dashboard** → **Networks** → **Tunnels** → 選你的 Tunnel → **Public Hostname**：

| 欄位 | 設定值 | 說明 |
|---|---|---|
| Subdomain / Domain | `colab` / `example.com` | 對應 `https://colab.example.com` |
| Path | 留空 | — |
| Service URL | `http://127.0.0.1:18080` | **必須是 `http://`**（非 `https://`），port **不可用 `8080`**（Colab 內建服務佔用） |
| Disable chunked encoding | 關閉（預設） | 開啟會破壞 SSE streaming |
| Cloudflare Access 登入牆 | 勿套用於此 hostname | 否則 API 請求會被登入頁擋下 |

**重要規則**：`cloudflared` **只能跑在 Colab VM 內**。同一顆 token 若同時跑在本機與 Colab，請求會被隨機分派導致時通時 `502`。

---

## 3. 使用方式

### 模式 A：`llm` + `claude`（文字模型與 WebUI，session `llm`）

```bash
# 啟動 Colab GPU + llama-server (Q6_K, -c 65536 -ctk q8_0 -ctv q8_0) + cloudflared
colab-ai llm                     # 預設 T4，可加 --gpu L4 / A100
colab-ai claude                  # 連上 Colab 啟動 Claude Code
colab-ai claude https://other.example.com  # 也可臨時指定其他網址

# 或 one-shot：開機＋進度條 → 直接進 claude → 離開時自動停機
colab-ai llm --gpu L4 --oneshot

# 也可用 --ssh 免 Cloudflare（需先建立 ~/.ssh/id_ed25519，Colab 不收 id_rsa）
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519
colab-ai llm --ssh --gpu T4 --oneshot
colab-ai video ./demo.mp4 --ssh --gpu L4 --oneshot
```

*(開機期間若帶 `--drive` 會在首次掛載 Google Drive `/content/drive/MyDrive/colab-llm` 快取模型與執行檔；但因目前上游 `colab drivemount` 容易觸發 WebSocket 斷線，通常建議直接不加 `--drive`。)*

### 模式 B：`video`（看影片畫面 OCR + 轉逐字稿，session `video`）

依序執行 `openai-whisper`（預設 `turbo`）釋放顯存後，以 `ffmpeg` 抽取最多 16 張關鍵影格，再交給 Vision GGUF（預設 `Qwen3.5-9B Q4_K_M` + `mmproj-F16.gguf`）讀取畫面文字並彙整成 Markdown 到 `./output/<檔名>.transcript.md`：

```bash
colab-ai video ./demo.mp4 --gpu L4 --oneshot
colab-ai video ./demo.mp4 --whisper medium --lang English --oneshot
colab-ai video ./demo.mp4 --model-url https://huggingface.co/.../model.gguf --mmproj-url https://huggingface.co/.../mmproj.gguf --oneshot
colab-ai video "https://example.com/video-url" --oneshot
colab-ai video ./demo.mp4 -o ./output/custom.md
```

也可直接寫死在 `~/.config/colab-ai/config.env`（`LLM_MODEL_URL`、`LLM_CTX`、`VIDEO_MODEL_URL`、`VIDEO_MMPROJ_URL`、`WHISPER_MODEL`、`VIDEO_LANG`）。

### 停機與檢查

```bash
colab-ai stop                  # 停掉 llm
colab-ai stop --session video  # 停掉 video
colab-ai stop --all            # 停掉所有活躍 VM
colab usage                    # 查看剩餘 Compute Units 與每小時耗點率
```

---

## 4. 端點驗證

用 `curl` 單行測健康檢查與 `/v1/messages`（多行貼上時若 `\` 後帶到空白會讓 zsh 拆斷指令，測試建議用單行）：

```bash
curl -fsS https://colab.example.com/health
```
```bash
curl -sS https://colab.example.com/v1/messages -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' -H 'x-api-key: 你的ANTHROPIC_AUTH_TOKEN' -d '{"model":"defiant-fable","max_tokens":32,"messages":[{"role":"user","content":"Say OK"}]}'
```

---

## 5. 效能與硬體參考

| 規格 | T4 | L4 | A100 (40GB) | 對實際體驗的影響 |
|---|---|---|---|---|
| VRAM 容量 | 16 GB | 24 GB | 40 GB | `T4` 上 `Q6_K` + 65k `q8_0` KV 實測佔 `9,155 / 15,360 MiB` |
| FP16 算力 | 65 TFLOPS | 242 TFLOPS | 312 TFLOPS | 影響 30k+ prompt 預處理與 `--see-video` 讀影格速度（`L4` 快約 3.7 倍） |
| 記憶體頻寬 | 300 GB/s | 300 GB/s | 1,555 GB/s | 影響吐字速度 `tok/s`（`A100` 快約 5 倍） |

加速選項：
- Claude Code 預設載入完整系統提示與工具約 **30k–33k tokens**；若不在意關閉自訂 skills/擴充提示，可在 `config.env` 加上 `CLAUDE_CODE_SIMPLE_SYSTEM_PROMPT=1` 明顯縮短首輪等待。
- 跑 `colab-ai video` 或想縮短長 prompt 預處理等待時，優先選 `--gpu L4`；`A100` 排隊較久且耗點高。

---

## 6. 常見錯誤排除

| 現象 / 錯誤訊息 | 原因 | 解法 |
|---|---|---|
| `couldn't bind HTTP server socket ... port: 8080` | Colab 本身佔用了 `8080` | 遠端已改綁 `18080` |
| `error code: 502` | `cloudflared` 跑錯機器（例如跑在本機）或 Service URL 錯 | 停掉本機 `cloudflared`，確認 Service URL 為 `http://127.0.0.1:18080` |
| `error code: 1033` | Tunnel 目前沒有任何 `cloudflared` 在線上 | 重新執行 `colab-ai llm` |
| `400 reasoning_effort "high" is not supported` | `plusIQ` 模板只接受 `low` / `medium` / `xhigh` | 在 `config.env` 設 `CLAUDE_CODE_EFFORT_LEVEL=medium` |
| `request (...) exceeds the available context size (16384)` | Claude Code 初始 prompt 已達 ~30k tokens | 伺服器已預設 `-c 65536 -ctk q8_0 -ctv q8_0` |
| `HTTP 503` while allocating `L4` / `A100` | Colab 該機型暫時滿載 | 改用 `--gpu T4` 或稍後再試 |
| `drivemount` `RuntimeError: Connection was lost` | 上游 `google-colab-cli` WebSocket 斷線 | 拿掉 `--drive`，或透過 `colab url` 於瀏覽器手動掛載 |
| `colab ssh` 回傳 HTTP 400 | `~/.ssh/` 只有 `id_rsa`，Colab 不接受 RSA | 若需手動 SSH，須先產生 `ssh-keygen -t ed25519` |

---

## 7. 安全注意事項

- **權限確認**：`Defiant-Fable` 為 uncensored 9B 模型，在 Claude Code 內請按 `Shift+Tab` **關閉 auto mode**，勿使用 `--dangerously-skip-permissions`。
- **API Key 保護**：有設定 `ANTHROPIC_AUTH_TOKEN` 時，`llama-server` 會對 `/v1/messages` 與 WebUI 啟用 `--api-key` 驗證，未帶密碼回 `401`。
- **Token 保密**：勿將包含 `CLOUDFLARE_TUNNEL_TOKEN` 或 `ANTHROPIC_AUTH_TOKEN` 的設定檔加入 git（`config.env` 應設 `0600` 並放在 `~/.config/colab-ai/`）。
- **用完停機**：不用時記得 `colab-ai stop --all` 停止消耗 Compute Units。
