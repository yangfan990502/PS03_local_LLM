#!/bin/bash
# Terminal chat for the Qwen4 server started by serve.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${PORT:-8080}"
exec python3 "$ROOT/scripts/chat.py" \
    --url "http://127.0.0.1:${PORT}" \
    --title "Qwen4-35B-A3B" \
    --temperature 1.0 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0 \
    "$@"
