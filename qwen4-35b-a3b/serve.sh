#!/bin/bash
# Qwen4-35B-A3B UD-Q5_K_XL on the existing CUDA llama.cpp image.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
IMAGE="${IMAGE:-deepseek-locate/llama.cpp:server-cuda}"
PORT="${PORT:-8080}"
CTX="${CTX:-32768}"
SHARD1="$ROOT/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf"
SHARD2="$ROOT/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf"

for shard in "$SHARD1" "$SHARD2"; do
    if [[ ! -f "$shard" ]]; then
        echo "missing model shard: $shard" >&2
        echo "run: python3 $ROOT/download.py" >&2
        exit 1
    fi
done

exec docker run --rm --gpus all \
    --name qwen4-35b-a3b \
    -p "${PORT}:8080" \
    -v "$ROOT:/models:ro" \
    "$IMAGE" \
    -m /models/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
    -c "$CTX" \
    -ngl 99 \
    -fa on \
    --jinja \
    --reasoning-effort high \
    --temp 1.0 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0 \
    --host 0.0.0.0 \
    --port 8080
