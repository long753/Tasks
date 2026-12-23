#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then
    echo "用法: bash $0 [--dry-run]" >&2
    exit 2
fi

export GPU=5,6,7
start=$(date +%s)
# 从宿主机入口计时，55 分钟触发同步保存，容器内另设硬时限。
export TRAIN_DEADLINE=$((start + 3570))
output=outputs/v3_spatial_b96
resume=()
if [[ -f "$output/last.pt" ]]; then resume=(--resume "$output/last.pt"); fi

echo "V3 Spatial | GPU=$GPU | batch=3x32 | $output"
exec bash scripts/train/launch_3090.sh "$@" --dataset datasets/lerobot_libero --task-index {30..39} \
    --device cuda --output "$output" --batch-size 96 --workers 2 --val-batch-size 32 --val-batches 4 \
    --steps 4500 --keep-every 500 --stop-at "$((start + 3300))" \
    --lr 1e-4 --temporal-lr 1e-4 --vision-lr 3e-6 --ema-momentum 0.996 "${resume[@]}"
