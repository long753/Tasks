#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

root="outputs/train_gated_spatial_20hz_s30k_ft10k_b${BATCH_SIZE:-4}"
dynamic="$root/dynamic"
if [[ -f "$root/dynamic_15k/last.pt" ]]; then
    dynamic="$root/dynamic_15k"
fi

echo "=== 完整评测 ==="
uv run --locked scripts/eval/eval_dynamic.py \
  --checkpoint "$dynamic/last.pt" \
  --suite libero_spatial \
  --levels l1 \
  --speeds 0.03 \
  --replan-steps 2 \
  --save-videos \
  --output "$dynamic/eval"

echo "=== 模型微调前 ==="
uv run --locked scripts/eval/eval_dynamic.py \
  --checkpoint "$root/static/last.pt" \
  --suite libero_spatial \
  --levels l1 \
  --speeds 0.03 \
  --replan-steps 2 \
  --save-videos \
  --output "$root/static/eval"
