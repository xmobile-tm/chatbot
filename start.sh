#!/bin/bash
# Run this once from your mac when you want to start the full stack.
# Edit the paths below to match where you cloned/downloaded things.

WHISPER_DIR="$HOME/whisper.cpp"
WHISPER_MODEL="$WHISPER_DIR/models/ggml-large-v3-turbo.bin"
LLAMA_DIR="$HOME/llama.cpp"                          # brew install llama.cpp puts binaries in PATH
QWEN_GGUF="$HOME/models/qwen3.5-9b-q4_k_m.gguf"     # download from HuggingFace (see below)
TTS_DIR="$HOME/qwen3-tts-apple-silicon"

echo "==> Starting whisper-server on :8080"
"$WHISPER_DIR/build/bin/whisper-server" \
  -m "$WHISPER_MODEL" \
  --host 127.0.0.1 \
  --port 8080 \
  --convert \           # auto-converts audio formats via ffmpeg
  --language ru \       # hint: expect Russian
  &

echo "==> Starting llama-server (Qwen3.5 9B) on :11434"
llama-server \
  -m "$QWEN_GGUF" \
  --host 127.0.0.1 \
  --port 11434 \
  --ctx-size 6144 \     # enough for ~10 conversation turns + RAG context
  -ngl 99 \             # offload all layers to Metal GPU
  --alias qwen3.5-9b \
  &

echo "==> Starting Qwen3-TTS server on :8200"
source "$TTS_DIR/.venv/bin/activate"
python "$TTS_DIR/tts_server.py" --port 8200 &

echo "==> Starting main backend on :9000"
source .venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 9000 --reload

# NOTE: Download Qwen3.5-9B GGUF from:
# https://huggingface.co/unsloth/Qwen3.5-9B-Instruct-GGUF
# Pick: Qwen3.5-9B-Instruct-Q4_K_M.gguf (~6.6 GB)
