#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

batch=${BATCH_SIZE:-4}
root="outputs/train_gated_spatial_20hz_s30k_ft10k_b${batch}"
static="$root/static"
dynamic="$root/dynamic"
train=(uv run --locked scripts/train/train.py --task-index {30..39}
    --device cuda --batch-size "$batch" --workers "${WORKERS:-2}"
    --temporal-lr 1e-4 --ema-momentum 0.996)
if [[ ${1:-} == --dry-run ]]; then
    train=(echo "${train[@]}")
fi

if [[ -f "$dynamic/last.pt" ]]; then
    source_args=(--resume "$dynamic/last.pt")
else
    source_args=()
    if [[ -f "$static/last.pt" ]]; then
        source_args=(--resume "$static/last.pt")
    fi
    "${train[@]}" --dataset datasets/lerobot_libero --output "$static" \
        --steps 30000 --lr 1e-4 --vision-lr 3e-6 "${source_args[@]}"
    source_args=(--init-from "$static/last.pt")
fi

exec "${train[@]}" --dataset datasets/lerobot_libero_dynamic --output "$dynamic" \
    --steps 10000 --lr 3e-5 --vision-lr 1e-6 "${source_args[@]}"
