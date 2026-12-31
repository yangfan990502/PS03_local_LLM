#!/bin/bash
# Unified V2 entry. Does not replace the V1 scripts.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m local_llm "$@"
