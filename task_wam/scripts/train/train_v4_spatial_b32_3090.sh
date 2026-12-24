#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then
    echo "用法: bash $0 [--dry-run]" >&2
    exit 2
fi

export GPU=6,7
unset TRAIN_DEADLINE
output=outputs/v4_spatial_b32
resume=()
if [[ -f "$output/last.pt" ]]; then resume=(--resume "$output/last.pt"); fi

# V4：逐词语言条件、7×7 视觉网格、主视角平移与本体遮盖增强、预热 + 余弦学习率。
# 双卡各 16 条（全局 batch 32），训练 12k 步并保留 6k 与最终检查点。
echo "V4 Spatial | GPU=$GPU | batch=2x16 | steps=12000 | $output"
exec bash scripts/train/launch_3090.sh "$@" --dataset datasets/lerobot_libero --task-index {30..39} \
    --device cuda --output "$output" --batch-size 32 --workers 2 --val-batch-size 32 --val-batches 4 \
    --steps 12000 --warmup-steps 500 --keep-every 6000 \
    --lr 1e-4 --temporal-lr 1e-4 --vision-lr 3e-6 --ema-momentum 0.996 "${resume[@]}"
