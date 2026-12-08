#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

source_checkpoint=outputs/train_spatial_jepa_wam_ft5k/last.pt
output=outputs/train_spatial_jepa_wam_ft15k

# 恢复第 5000 步的训练状态，沿用原优化器和学习率，再训练 10000 步。
uv run --locked scripts/train.py \
  --config config/train.yaml \
  --resume "$source_checkpoint" \
  --vision-model models/DINOv3-ViT-S-plus \
  --task-index 30 31 32 33 34 35 36 37 38 39 \
  --world-context-fusion \
  --device cuda --steps 15000 --batch-size 4 --workers 2 \
  --vision-lr 3e-6 --ema-momentum 0.996 \
  --output "$output"

# 只评估微调后的检查点，沿用 Spatial 的 50 回合设置。
uv run --locked --extra sim scripts/eval.py \
  --checkpoint "$output/last.pt" \
  --suite libero_spatial --episodes 5 --steps 8 --seed 42 \
  --output "$output/eval"