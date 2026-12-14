package remote

import _ "embed"

// ServePy provisions llama-server and cloudflared on a Colab GPU runtime.
//
//go:embed serve.py
var ServePy string

// VideoPy transcribes audio with Whisper and analyzes keyframes with a vision LLM.
//
//go:embed video.py
var VideoPy string
