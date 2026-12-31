#!/bin/bash
# Start DeepSeek-R1-Distill-Qwen-32B Q6_K with llama.cpp inside the CUDA image.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="$ROOT/models/DeepSeek-R1-Distill-Qwen-32B-Q6_K.gguf"
IMAGE="${IMAGE:-deepseek-locate/llama.cpp:server-cuda}"
PORT="${PORT:-8080}"
CTX="${CTX:-16384}"
EXPECTED=26886154400

if [[ ! -f "$MODEL" ]]; then
    echo "model file is not here yet: $MODEL" >&2
    exit 1
fi

size="$(stat -c%s "$MODEL")"
if [[ "$size" != "$EXPECTED" ]]; then
    echo "model download is incomplete ($size / $EXPECTED bytes)" >&2
    exit 1
fi

exec docker run --rm --gpus all \
    --name deepseek-r1-32b \
    -p "${PORT}:8080" \
    -v "$ROOT/models:/models:ro" \
    "$IMAGE" \
    -m /models/DeepSeek-R1-Distill-Qwen-32B-Q6_K.gguf \
    -c "$CTX" \
    -ngl 99 \
    -fa on \
    --temp 0.6 \
    --top-p 0.95 \
    --host 0.0.0.0 \
    --port 8080
