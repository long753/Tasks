#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

# 宿主机 glibc 过旧，使用已配置好 PyTorch 的容器环境。
if [[ ! -f /.dockerenv ]]; then
    tty=()
    if [[ -t 0 && -t 1 ]]; then
        tty=(-t)
    fi
    exec docker exec -i "${tty[@]}" -w "$PWD" chenlong bash scripts/train/train_spatial_3090.sh "$@"
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=7
export BATCH_SIZE=16 WORKERS=4
export PATH="$HOME/.local/uv/bin:$PATH"
runtime="$HOME/.local/share/task_wam"
export UV_PROJECT_ENVIRONMENT="$runtime/libero40-env"
export UV_CACHE_DIR="$runtime/uv-cache" UV_NO_SYNC=1 UV_OFFLINE=1
export TMPDIR="$runtime/tmp" MPLCONFIGDIR="$runtime/matplotlib"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

exec bash scripts/train/train_spatial.sh "$@"
