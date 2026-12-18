#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

root=${1:-outputs/train_full_gated_s100k_b32}
if (( $# )); then shift; fi
shopt -s nullglob
checkpoints=("$root"/step_[0-9]*.pt)
if (( ! ${#checkpoints[@]} )); then
    echo "No step checkpoints in $root" >&2
    exit 1
fi
mapfile -t checkpoints < <(printf '%s\n' "${checkpoints[@]}" | sort -V)
exec uv run --locked scripts/eval/diagnose.py --checkpoint "${checkpoints[@]}" "$@"
