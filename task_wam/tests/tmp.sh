#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

echo "=== 完整评测 ==="
uv run --locked scripts/eval/eval_dynamic.py \
  --checkpoint outputs/train_temporal_spatial_s20k_ft10k_b4/dynamic/last.pt \
  --suite libero_spatial \
  --levels l1 \
  --speeds 0.03 \
  --replan-steps 2 \
  --save-videos \
  --output outputs/train_temporal_spatial_s20k_ft10k_b4/dynamic/eval

echo "=== 模型微调前 ==="
uv run --locked scripts/eval/eval_dynamic.py \
  --checkpoint outputs/train_temporal_spatial_s20k_ft10k_b4/static/last.pt \
  --suite libero_spatial \
  --levels l1 \
  --speeds 0.03 \
  --replan-steps 2 \
  --save-videos \
  --output outputs/train_temporal_spatial_s20k_ft10k_b4/static/eval
