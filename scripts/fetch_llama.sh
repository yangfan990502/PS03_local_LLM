#!/bin/bash
# Fetch the llama.cpp revision this deployment was built from.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/llama.cpp"
COMMIT="4f9c6e7bfd87267bc80fee13132d0c6227ccf247"

if [[ -d "$DEST/.git" ]]; then
    echo "llama.cpp already present: $DEST"
    exit 0
fi

mkdir -p "$DEST"
git -C "$DEST" init
git -C "$DEST" remote add origin https://github.com/ggml-org/llama.cpp.git
git -C "$DEST" fetch --depth 1 origin "$COMMIT"
git -C "$DEST" checkout --detach FETCH_HEAD
echo "checked out $COMMIT"
