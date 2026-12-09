#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# 四个 Spatial 检查点使用相同的新种子和闭环评估设置。
for run in \
  train_spatial_jepa_wam \
  train_spatial_jepa_wam_ft5k \
  train_spatial_jepa_wam_ft15k \
  train_spatial_jepa_wam_ft20k
do
  uv run --locked --extra sim scripts/eval.py \
    --checkpoint "outputs/$run/last.pt" \
    --suite libero_spatial --episodes 5 \
    --steps 8 --max-steps 280 --seed 123 \
    --output "outputs/eval_spatial_jepa_wam_seed123/$run"
done