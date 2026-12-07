#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

steps=${STEPS:-20000}
batch_size=${BATCH_SIZE:-4}
workers=${WORKERS:-2}
config=${TRAIN_CONFIG:-config/train.yaml}
output_root=${OUTPUT_ROOT:-outputs}

train_suite() {
    local suite=$1
    shift
    local output="$output_root/train_${suite}_s${steps}_b${batch_size}"
    local checkpoint="$output/last.pt"
    local -a args=(
        --config "$config"
        --task-index "$@"
        --steps "$steps"
        --batch-size "$batch_size"
        --workers "$workers"
        --output "$output"
    )
    printf '\n=== %s: %s ===\n' "$suite" "$output"
    if [[ -f "$checkpoint" ]]; then
        printf '继续训练：%s\n' "$checkpoint"
        args+=(--resume "$checkpoint")
    fi
    uv run --locked scripts/train.py "${args[@]}"
}

# 这里使用数据集的全局任务编号，不是仿真的套件内编号。
train_suite spatial {30..39}
train_suite object {20..29}
train_suite goal {10..19}
train_suite long {0..9}
