#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

root=${1:-outputs/v2_full_b32}
if (( $# )); then shift; fi
exec uv run --no-sync scripts/eval/diagnose_encoder.py \
    --checkpoint "$root"/step_{40000,90000,100000}.pt "$@"
