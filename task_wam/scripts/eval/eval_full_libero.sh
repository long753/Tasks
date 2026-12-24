#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then
    echo "用法: bash $0 [--dry-run]" >&2
    exit 2
fi

root=outputs/v4_full_b32
episodes=5

# 每套 10 个任务；单任务结果或其他回合数的评测不能算作完成。
completed() {
    [[ -s "$1/summary.json" && -s "$1/per_episode.csv" ]] || return 1
    uv run --no-sync python - "$1/summary.json" "$2" "$3" "$episodes" <<'PY'
import json
import sys

path, checkpoint, suite, episodes = sys.argv[1:]
with open(path) as f:
    summary = json.load(f)
tasks = summary["by_task"]
complete = (
    summary["checkpoint"] == checkpoint
    and summary["suite"] == suite
    and summary["seed"] == 42
    and summary["ode_steps"] == 8
    and summary["episodes"] == 10 * int(episodes)
    and {t["task_id"] for t in tasks} == set(range(10))
    and all(t["episodes"] == int(episodes) for t in tasks)
)
sys.exit(0 if complete else 1)
PY
}

for step in 50000 40000 30000 20000 10000; do
    checkpoint="$root/step_$step.pt"
    checked=false
    for name in spatial long goal object; do
        suite="libero_$name"
        if [[ $name == long ]]; then suite=libero_10; fi
        output="$root/eval_step_$step/$name"
        if completed "$output" "$checkpoint" "$suite"; then
            echo "已完成，跳过: $step / $name"
            continue
        fi
        if [[ $checked == false ]]; then
            if ! uv run --no-sync python -c 'import sys, zipfile; sys.exit(not zipfile.is_zipfile(sys.argv[1]))' "$checkpoint"; then
                echo "检查点缺失或不完整，请确认传输已完成: $checkpoint" >&2
                [[ ${1:-} == --dry-run ]] || exit 1
            fi
            checked=true
        fi
        cmd=(uv run --locked --extra sim scripts/eval/eval.py
            --checkpoint "$checkpoint" --suite "$suite" --episodes "$episodes" --video-dir "$output")
        echo "待评测: $step / $name"
        if [[ ${1:-} == --dry-run ]]; then
            echo "${cmd[*]}"
        else
            "${cmd[@]}"
        fi
    done
done
