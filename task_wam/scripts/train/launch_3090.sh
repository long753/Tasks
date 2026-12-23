#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${GPU:-5,6}
if [[ ! -f /.dockerenv ]]; then
    tty=()
    if [[ -t 0 && -t 1 ]]; then tty=(-t); fi
    exec docker exec -i "${tty[@]}" -e GPU="$CUDA_VISIBLE_DEVICES" \
        -e TRAIN_DEADLINE="${TRAIN_DEADLINE:-}" -w "$PWD" chenlong \
        bash scripts/train/launch_3090.sh "$@"
fi

export PATH="$HOME/.local/uv/bin:$PATH"
runtime="$HOME/.local/share/task_wam"
export UV_PROJECT_ENVIRONMENT="$runtime/libero40-env"
export UV_CACHE_DIR="$runtime/uv-cache" UV_NO_SYNC=1 UV_OFFLINE=1
export TMPDIR="$runtime/tmp" MPLCONFIGDIR="$runtime/matplotlib"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
launch=(uv run --locked)
if (( ${#devices[@]} > 1 )); then
    launch+=(torchrun --standalone --nproc-per-node="${#devices[@]}")
fi
if [[ -n ${TRAIN_DEADLINE:-} ]]; then
    remaining=$((TRAIN_DEADLINE - $(date +%s)))
    if (( remaining <= 0 )); then echo "训练截止时间已过" >&2; exit 1; fi
    launch=(timeout --kill-after=15s "${remaining}s" "${launch[@]}")
fi
if [[ ${1:-} == --dry-run ]]; then
    shift
    launch=(echo "${launch[@]}")
fi
exec "${launch[@]}" scripts/train/train.py "$@"
