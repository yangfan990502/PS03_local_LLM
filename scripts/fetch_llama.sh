#!/bin/bash
# Fetch the llama.cpp revision this deployment was built from.
# Refuse to overwrite a dirty or mismatched checkout.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/llama.cpp"
COMMIT="4f9c6e7bfd87267bc80fee13132d0c6227ccf247"
STAMP="$DEST/.ps03-commit"

write_stamp() {
    printf '%s\n' "$COMMIT" > "$STAMP"
}

if [[ -d "$DEST/.git" ]]; then
    HEAD="$(git -C "$DEST" rev-parse HEAD)"
    if [[ "$HEAD" != "$COMMIT" ]]; then
        echo "llama.cpp HEAD is $HEAD, expected $COMMIT" >&2
        echo "refusing to overwrite the existing checkout" >&2
        exit 1
    fi
    if [[ -n "$(git -C "$DEST" status --porcelain)" ]]; then
        echo "llama.cpp has uncommitted changes; refusing to build" >&2
        git -C "$DEST" status --porcelain >&2
        exit 1
    fi
    write_stamp
    echo "llama.cpp already present at $COMMIT"
    exit 0
fi

if [[ -d "$DEST" && -f "$STAMP" ]]; then
    HAVE="$(tr -d '[:space:]' < "$STAMP")"
    if [[ "$HAVE" != "$COMMIT" ]]; then
        echo "llama.cpp stamp is $HAVE, expected $COMMIT" >&2
        exit 1
    fi
    echo "llama.cpp already present at $COMMIT"
    exit 0
fi

mkdir -p "$DEST"
git -C "$DEST" init
git -C "$DEST" remote add origin https://github.com/ggml-org/llama.cpp.git
git -C "$DEST" fetch --depth 1 origin "$COMMIT"
git -C "$DEST" checkout --detach FETCH_HEAD
HEAD="$(git -C "$DEST" rev-parse HEAD)"
if [[ "$HEAD" != "$COMMIT" ]]; then
    echo "fetched $HEAD, expected $COMMIT" >&2
    exit 1
fi
write_stamp
echo "checked out $COMMIT"
