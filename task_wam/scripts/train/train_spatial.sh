#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

root=outputs/train_temporal_spatial_s20k_ft10k_b4
static="$root/static"
dynamic="$root/dynamic"
train=(uv run --locked scripts/train/train.py
    --task-index {30..39} --world-context-fusion
    --history-length 4 --history-stride 2
    --device cuda --batch-size 4 --workers 2
    --temporal-lr 1e-4 --ema-momentum 0.996)

if [[ ${1:-} == --dry-run ]]; then
    train=(echo "${train[@]}")
fi

# 第一阶段：静态 Spatial，从预训练编码器开始。动态阶段已有存档时无需再加载静态模型。
echo "=== 第一阶段：静态 Spatial ==="
if [[ ! -f "$dynamic/last.pt" ]]; then
    source_args=()
    if [[ -f "$static/last.pt" ]]; then
        source_args=(--resume "$static/last.pt")
    fi
    "${train[@]}" --dataset datasets/lerobot_libero --output "$static" \
        --steps 20000 --lr 1e-4 --vision-lr 3e-6 "${source_args[@]}"
    source_args=(--init-from "$static/last.pt")
else
    source_args=(--resume "$dynamic/last.pt")
fi

# 第二阶段：迁移模型和 EMA 权重，使用动态 Spatial 独立微调 10k 步。
echo "=== 第二阶段：动态 Spatial ==="
"${train[@]}" --dataset datasets/lerobot_libero_dynamic --output "$dynamic" \
    --steps 10000 --lr 3e-5 --vision-lr 1e-6 "${source_args[@]}"
