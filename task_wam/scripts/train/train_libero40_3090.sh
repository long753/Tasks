#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

output=outputs/train_gated_libero40_20hz_s100k_b32
resume=()
if [[ -f "$output/last.pt" ]]; then resume=(--resume "$output/last.pt"); fi

exec bash scripts/train/launch_3090.sh "$@" --dataset datasets/lerobot_libero --output "$output" \
    --device cuda --batch-size 32 --workers 4 --steps 100000 --keep-every 10000 \
    --lr 1e-4 --temporal-lr 1e-4 --vision-lr 3e-6 --ema-momentum 0.996 "${resume[@]}"
