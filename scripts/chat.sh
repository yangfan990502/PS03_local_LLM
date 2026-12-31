#!/bin/bash
# Multi-turn terminal chat. The model stays in the already running server.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec python3 "$ROOT/scripts/chat.py" "$@"
