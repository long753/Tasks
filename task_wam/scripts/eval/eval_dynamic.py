"""Evaluate a WAM checkpoint with LIBERO-Dynamic's official synchronous realtime-v2 runner."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from statistics import mean

import yaml
from progress import EvalProgress
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmark/LIBERO-Dynamic"
LIBERO = BENCH / "libero/libero"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
LEVELS = ("l1", "l2", "l3")
SPEEDS = (0.03, 0.06, 0.09)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--eval-python", type=Path, default=Path.home() / "miniconda3/envs/libero-dynamic/bin/python")
    parser.add_argument("--suite", choices=(*SUITES, "all"), default="all")
    parser.add_argument("--task-id", type=int, choices=range(10))
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=LEVELS)
    parser.add_argument("--speeds", nargs="+", type=float, choices=SPEEDS, default=SPEEDS)
    parser.add_argument("--traj-indices", nargs="+", type=int, choices=range(5), default=range(5))
    parser.add_argument("--init-state-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=8, help="Euler steps per flow")
    parser.add_argument("--replan-steps", type=int, default=2, help="20 Hz commands per policy request (default: 2)")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-videos", action="store_true", help="Record both model views at 60 fps")
    parser.add_argument("--save-step-trace", action="store_true")
    parser.add_argument("--latency-ms", type=float, help="Override automatic median calibration with a fixed latency")
    parser.add_argument("--static-summary", type=Path, help="Matched single-suite eval.py report for SR retention")
    args = parser.parse_args()
    if args.task_id is not None and args.suite == "all":
        parser.error("--task-id requires a single --suite")
    if min(args.steps, args.replan_steps, args.max_steps) < 1 or min(args.init_state_id, args.seed) < 0:
        parser.error("steps must be positive; seed and initial state must be nonnegative")
    if args.latency_ms is not None and (not math.isfinite(args.latency_ms) or args.latency_ms < 0):
        parser.error("--latency-ms must be finite and nonnegative")
    for name in ("levels", "speeds", "traj_indices"):
        setattr(args, name, list(dict.fromkeys(getattr(args, name))))
    args.output = args.output.resolve()
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.eval_python = args.eval_python.absolute()
    return args


def item_ids(args):
    suites = SUITES if args.suite == "all" else [args.suite]
    tasks = range(10) if args.task_id is None else [args.task_id]
    return [
        f"{suite}_task{task:02d}__{level}__traj{traj:02d}"
        for level, suite, task, traj in product(args.levels, suites, tasks, args.traj_indices)
    ]


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def speed_configs(directory, levels, speed):
    # 与官方 speed sweep 一致，只改副本里的 alpha_mps，保留任务级 carrier 和所有轨迹参数。
    def patch(node):
        if isinstance(node, dict):
            if "alpha_mps" in node:
                node["alpha_mps"] = speed
            for child in node.values():
                patch(child)
        elif isinstance(node, list):
            for child in node:
                patch(child)

    directory.mkdir(parents=True, exist_ok=True)
    for level in levels:
        name = f"libero_dynamic_{level}.yaml"
        config = yaml.safe_load((LIBERO / "dynamic_configs" / name).read_text())
        patch(config)
        (directory / name).write_text(yaml.safe_dump(config, sort_keys=False))


@contextmanager
def policy_server(args, work):
    cmd = [
        sys.executable,
        str(ROOT / "scripts/eval/serve_wam.py"),
        "--checkpoint",
        str(args.checkpoint),
        "--device",
        args.device,
        "--steps",
        str(args.steps),
        "--seed",
        str(args.seed),
        "--replan-steps",
        str(args.replan_steps),
        "--timing-file",
        str(work / "timing.json"),
    ]
    log = work / "policy_server.log"
    with (
        log.open("a") as stream,
        subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=stream, text=True) as proc,
    ):
        try:
            assert proc.stdout is not None
            ready = proc.stdout.readline()
            if not ready:
                reason = log.read_text().strip().splitlines()
                raise SystemExit(f"WAM server failed to start: {reason[-1] if reason else log}")
            port, _ = map(int, ready.split())
            latency = calibrate(args, port, work)
            write_json(work / "timing.json", {"latency_seconds": latency})
            yield port, latency
        finally:
            proc.terminate()


class _Progress(EvalProgress):
    publish: Callable[[str], None]

    def worker_line(self, line):
        # 官方单 worker 依次打印回合开始和结束；仅正常结束的回合计入续测进度。
        if match := re.fullmatch(r"\[worker 0\] \[\d+/\d+\] libero_(\S+)", line):
            self.start_episode(match[1].replace("__", "/").replace("_task", "/"))
        elif line.startswith("[worker 0] ") and " status=ok " in line:
            self.publish(line.split()[2])
            self.finish_episode(" success=True " in line)
        else:
            return False
        return True


def benchmark(args, port, script, *flags, progress=None):
    env = dict(
        os.environ,
        PYTHONPATH=f"{BENCH}:{BENCH / 'scripts'}",
        LIBERO_CONFIG_PATH=str(LIBERO / "configs"),
        MUJOCO_GL="egl",
        LIBERO_DYNAMIC_AUTO_FINALIZE="false",
    )
    cmd = [
        args.eval_python,
        "-u",
        BENCH / "scripts" / script,
        "--openpi-port",
        port,
        "--camera-size",
        256,
        "--openpi-resize-size",
        256,
        "--replan-steps",
        args.replan_steps,
        "--seed",
        args.seed,
        "--init-state-id",
        args.init_state_id,
        *flags,
    ]
    with subprocess.Popen(
        list(map(str, cmd)), env=env, cwd=BENCH, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as proc:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip()
            if line.startswith(("[Warning]: datasets path ", "[info] using task orders ")):
                continue
            if progress is None or not progress.worker_line(line):
                tqdm.write(line)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, proc.args)


def calibrate(args, port, work):
    path = work / "latency.json"
    if args.latency_ms is not None:
        write_json(path, {"source": "manual", "seconds": args.latency_ms / 1000})
        return args.latency_ms / 1000
    if not path.exists():
        print("Calibrating end-to-end latency (8 warmup + 88 retained requests)...", flush=True)
        # The official calibrator uses one websocket across all items, without a reset message.
        samples = 8
        write_json(work / "timing.json", {"samples_per_item": samples})
        benchmark(
            args,
            port,
            "calibrate_openpi_latency.py",
            "--output-json",
            path,
            "--levels",
            "l1",
            "--samples-per-item",
            samples,
        )
    return json.loads(path.read_text())["summary"]["median_seconds"]


def completed(directory):
    # 每个回合有独立 manifest；中断后不依赖整轮结束才生成的 summary。
    rows = {}
    for path in sorted(directory.glob("run_*/l*/*/manifests/*.json")):
        try:
            row = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue  # Interrupted while writing this episode.
        if row["status"] == "ok":
            rows[row["item_id"]] = row
    return rows


def evaluate(args, port, directory, speed, pending, latency, progress, publish):
    config = directory / "config"
    speed_configs(config, args.levels, speed)
    run = directory / f"run_{len(list(directory.glob('run_*'))):04d}"
    run.mkdir()
    write_json(run / "pending.json", pending)

    def publish_item(item):
        suite_task, level, _ = item.split("__")
        suite = suite_task.rsplit("_task", 1)[0]
        manifest = run / level / suite / "manifests" / f"{item}.json"
        publish(speed, json.loads(manifest.read_text()))

    progress.publish = publish_item
    benchmark(
        args,
        port,
        "eval_dynamic_formal.py",
        "--config-dir",
        config,
        "--output-dir",
        run,
        "--item-ids-file",
        run / "pending.json",
        "--levels",
        *args.levels,
        "--traj-indices",
        *args.traj_indices,
        "--policy",
        "openpi_ws",
        "--latency-source",
        "fixed",
        "--calibrated-latency-seconds",
        latency,
        "--stop-on-success",
        "--max-steps",
        args.max_steps,
        "--num-workers",
        1,
        "--save-videos" if args.save_videos else "--no-save-videos",
        "--model-input-video-layout",
        "dual",
        "--save-step-trace" if args.save_step_trace else "--no-save-step-trace",
        progress=progress,
    )
    for line in (run / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["status"] != "ok":
            raise RuntimeError(f"{row['item_id']}: {row['error']} (see {row['manifest']})")


def episode_record(output, speed, row):
    # 输出和项目缓存共用已完成的视频，清理缓存不会删除结果。
    result = "success" if row["success"] else "fail"
    stem = f"{row['suite'].removeprefix('libero_')}_t{row['task_id']:02d}_{row['level']}_traj{row['traj_index']:02d}"
    stem += f"_{speed:.2f}_{result}"
    files = {}
    for key, folder, suffix in (("model_input_video", "videos", ".mp4"), ("step_trace", "traces", ".jsonl")):
        if row[key]:
            path = output / folder / (stem + suffix)
            path.parent.mkdir(exist_ok=True)
            if not path.exists() or not path.samefile(row[key]):
                path.hardlink_to(row[key])
            files[folder] = str(path.relative_to(output))
    controller = row["controller_summary"]
    return {
        "speed_mps": speed,
        **{k: row[k] for k in ("item_id", "suite", "task_id", "level", "traj_index", "success", "steps")},
        "qa_ok": row["diagnostics"]["ok"],
        "requests": controller["policy_requests"],
        "mean_latency_ms": controller["policy_latency_mean_s"] * 1000,
        "fixed_latency_ms": row["calibrated_latency_seconds"] * 1000,
        "action_delta_l2": row["action_metrics"]["action_delta_l2"]["mean"],
        "qa_flags": "; ".join(f"{f['target']}:{f['type']}" for f in row["diagnostics"]["flags"]),
        "video": files.get("videos"),
        **({"trace": files["traces"]} if "traces" in files else {}),
    }


def metrics(rows):
    successes = sum(r["success"] for r in rows)
    requests = sum(r["requests"] for r in rows)
    deltas = [r["action_delta_l2"] for r in rows if r["action_delta_l2"] is not None]
    return {
        "episodes": len(rows),
        "successes": successes,
        "success_rate": successes / len(rows),
        "qa_pass_rate": mean(r["qa_ok"] for r in rows),
        "mean_steps": mean(r["steps"] for r in rows),
        "mean_latency_ms": sum(r["mean_latency_ms"] * r["requests"] for r in rows) / requests,
        "mean_action_delta_l2": mean(deltas) if deltas else None,
    }


def static_rate(args):
    if not args.static_summary:
        return None
    ref = json.loads(args.static_summary.read_text())
    tasks = set(range(10)) if args.task_id is None else {args.task_id}
    expected = {
        "suite": args.suite,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "ode_steps": args.steps,
        "replan_actions": args.replan_steps,
    }
    if (
        args.init_state_id != 0
        or any(ref[k] != v for k, v in expected.items())
        or Path(ref["checkpoint"]).resolve() != args.checkpoint
        or {t["task_id"] for t in ref["by_task"]} != tasks
        or any(t["episodes"] != 1 for t in ref["by_task"])
    ):
        raise SystemExit(
            "Static reference must match checkpoint, suite, tasks, seed, step settings and initial state 0 only."
        )
    return ref["success_rate"]


def report(args, rows, baseline, settings):
    from matplotlib.figure import Figure

    summary: dict = {
        "checkpoint": str(args.checkpoint),
        "control_mode": "sync_hold",
        **metrics(rows),
        "fixed_latency_ms": rows[0]["fixed_latency_ms"],
        "settings": settings,
    }
    for name, key in (("by_speed", "speed_mps"), ("by_suite", "suite"), ("by_motion", "level")):
        groups = defaultdict(list)
        for row in rows:
            groups[str(row[key])].append(row)
        summary[name] = {label: metrics(group) for label, group in groups.items()}
    if baseline is not None:
        summary["static_success_rate"] = baseline
        for score in summary["by_speed"].values():
            score["sr_retention"] = score["success_rate"] / baseline if baseline else None
    with (args.output / "per_episode.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig = Figure(figsize=(11, 4), layout="constrained")
    for ax, key, title in zip(
        fig.subplots(1, 3), ("by_speed", "by_motion", "by_suite"), ("Speed (m/s)", "Motion", "Suite"), strict=True
    ):
        data = summary[key]
        bars = ax.bar([k.removeprefix("libero_") for k in data], [100 * v["success_rate"] for v in data.values()])
        ax.bar_label(bars, fmt="%.1f%%")
        ax.set(title=title, ylim=(0, 110), ylabel="Success (%)")
    fig.savefig(args.output / "success_rate.png", dpi=150)
    write_json(args.output / "summary.json", summary)
    return summary


def main():
    args = parse_args()
    baseline = static_rate(args)
    ids = item_ids(args)
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k not in ("output", "eval_python", "static_summary")}
    settings["checkpoint"] = str(args.checkpoint)
    with args.checkpoint.open("rb") as stream:
        settings["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    total = len(ids) * len(args.speeds)
    # 旧版中断的评测仍从原位置续测，避免破坏 manifest 中的绝对路径。
    work = args.output / ".dynamic-work"
    if not work.exists():
        key = hashlib.sha256(os.fsencode(args.output)).hexdigest()
        cache = ROOT if ROOT.stat().st_dev == args.output.stat().st_dev else args.output.parent
        work = cache / ".cache" / "dynamic" / key
    summary = args.output / "summary.json"
    if summary.exists():
        saved = json.loads(summary.read_text())
        if saved.get("settings") != settings or saved.get("static_success_rate") != baseline:
            raise SystemExit("Existing report has different settings; use a new --output directory.")
        if saved["episodes"] == total:
            print(f"Already completed: {saved['successes']}/{total} successes; results: {args.output}")
            return
        if not work.exists():
            raise SystemExit("Incomplete evaluation without resume cache; use a new --output directory.")
    if (args.output / "settings.json").exists():
        raise SystemExit("Legacy evaluation directory; use a new --output directory.")
    path = work / "settings.json"
    if work.exists():
        if not path.is_file() or json.loads(path.read_text()) != settings:
            raise SystemExit("Evaluation settings or checkpoint changed; use a new --output directory.")
    else:
        work.mkdir(parents=True)
        write_json(path, settings)
    directories = {speed: work / f"speed_{speed:.2f}" for speed in args.speeds}
    results = {speed: completed(directory) for speed, directory in directories.items()}
    done = sum(map(len, results.values()))
    rows = [episode_record(args.output, speed, row) for speed, group in results.items() for row in group.values()]

    def publish(speed, row):
        rows.append(episode_record(args.output, speed, row))
        if len(rows) < total:
            report(args, rows, baseline, settings)

    if done < total:
        successes = sum(row["success"] for group in results.values() for row in group.values())
        print(f"LIBERO-Dynamic: {done}/{total} completed; loading policy...", flush=True)
        with policy_server(args, work) as (port, latency), _Progress(total, "动态评测", done, successes) as progress:
            for speed, directory in directories.items():
                pending = [item for item in ids if item not in results[speed]]
                if pending:
                    progress.set_description(f"动态评测 {speed:.2f}m/s")
                    evaluate(args, port, directory, speed, pending, latency, progress, publish)
    if len(rows) != total:
        raise RuntimeError("Incomplete evaluation; rerun the same command to resume.")
    summary = report(args, rows, baseline, settings)
    print(f"Success: {summary['successes']}/{total} ({summary['success_rate']:.1%}); results: {args.output}")
    shutil.rmtree(work)


if __name__ == "__main__":
    main()
