#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

static=outputs/train_gated_spatial_20hz_s20k_ft10k_b32/static/last.pt
mixed=outputs/train_gated_spatial_20hz_s20k_mix3k_b32/mixed
if [[ -f "$mixed/last.pt" ]]; then
    source_args=(--resume "$mixed/last.pt")
else
    source_args=(--init-from "$static")
fi

exec bash scripts/train/launch_3090.sh "$@" --dataset datasets/lerobot_libero --task-index {30..39} \
    --device cuda --batch-size 32 --workers 4 --temporal-lr 1e-4 --ema-momentum 0.996 \
    --output "$mixed" --mix-dataset datasets/lerobot_libero_dynamic \
    --steps 3000 --lr 1e-5 --vision-lr 5e-7 "${source_args[@]}"
