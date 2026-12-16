"""Compare sampled, averaged, and current-image goals in paired LIBERO rollouts."""

import argparse
import json
from contextlib import closing
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.eval.eval import DATASET_SUITES, REPLAN_ACTIONS, configure_libero, make_env, rollout_policy
from task_wam.policy import WAMPolicy

MODES = ("single", "mean", "copy_current")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=DATASET_SUITES, default="libero_spatial")
    parser.add_argument("--task-id", type=int, nargs="+", default=[1])
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--steps", type=int, default=8, help="Euler steps per flow")
    parser.add_argument("--mean-samples", type=int, default=8)
    parser.add_argument("--max-steps", type=int, help="Default: the suite's full rollout budget")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--videos", action="store_true", help="Save a dual-camera MP4 for each rollout")
    args = parser.parse_args()
    if min(args.episodes, args.steps) < 1 or args.mean_samples < 2:
        parser.error("--episodes and --steps must be positive; --mean-samples must be at least 2")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    return args


def _summarize(rows: pd.DataFrame) -> dict:
    modes = rows.groupby("mode", sort=False)
    overall = modes.agg(successes=("success", "sum"), episodes=("success", "size"))
    overall["success_rate"] = overall["successes"] / overall["episodes"]
    overall["mean_replan_ms"] = modes["total_replan_ms"].sum() / modes["replans"].sum().replace(0, np.nan)
    by_task = rows.groupby(["task_id", "mode"])["success"].agg(successes="sum", episodes="size")
    paired = rows.pivot(index=["task_id", "episode"], columns="mode", values="success")
    comparisons = {}
    for baseline, candidate in combinations(overall.index, 2):
        delta = paired[candidate] - paired[baseline]
        comparisons[f"{candidate}_vs_{baseline}"] = {
            "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
            "ties": int((delta == 0).sum()),
        }
    return {
        "by_mode": overall.to_dict("index"),
        "by_task": by_task.reset_index().to_dict("records"),
        "paired": comparisons,
    }


def main() -> None:
    args = parse_args()
    configure_libero()
    from lerobot.envs.libero import TASK_SUITE_MAX_STEPS
    from lerobot.processor.env_processor import LiberoProcessorStep
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = sorted(set(args.task_id))
    if any(not 0 <= task < len(suite.tasks) for task in task_ids):
        raise SystemExit("--task-id must be a valid index in the selected suite")
    budget = args.max_steps or TASK_SUITE_MAX_STEPS[suite.name]
    policy = WAMPolicy.from_checkpoint(args.checkpoint, torch.device(args.device))
    if policy.model.world is None:
        raise SystemExit("The checkpoint has no World Model.")
    processor = LiberoProcessorStep()
    args.output.mkdir(parents=True)
    if args.videos:
        (args.output / "videos").mkdir()

    rows = []
    goal_counts = dict(zip(MODES, (1, args.mean_samples, 0), strict=True))
    for task_id in task_ids:
        task = suite.get_task(task_id).language
        text = policy.encode_task(task)
        if policy.device.type == "cuda":
            torch.cuda.synchronize(policy.device)
        for episode in range(args.episodes):
            seed = (args.seed + episode) % 2**32
            initial_observations = set()
            for mode, goal_samples in goal_counts.items():
                video = None
                if args.videos:
                    video = args.output / "videos" / f"task{task_id:03d}_episode{episode:03d}_{mode}.mp4"
                with closing(make_env(suite, task_id, seed)) as env:
                    result = rollout_policy(
                        policy,
                        processor,
                        env,
                        text,
                        episode=episode,
                        seed=seed,
                        goal_samples=goal_samples,
                        ode_steps=args.steps,
                        budget=budget,
                        video=video,
                    )
                initial_observations.add(result["initial_observation_sha256"])
                rows.append(
                    {
                        "task_id": task_id,
                        "task": task,
                        "episode": episode,
                        "seed": seed,
                        "mode": mode,
                        "goal_samples": goal_samples,
                        "video": str(video) if video else "",
                        **result,
                    }
                )
                print(
                    f"task={task_id} episode={episode} mode={mode} success={result['success']} steps={result['steps']}",
                    flush=True,
                )
            if len(initial_observations) != 1:
                raise RuntimeError(f"Initial observations differed across modes for task {task_id}, episode {episode}")

    table = pd.DataFrame(rows)
    table.to_csv(args.output / "per_episode.csv", index=False)
    summary = {
        "checkpoint": str(args.checkpoint),
        "suite": args.suite,
        "task_ids": task_ids,
        "episodes_per_task": args.episodes,
        "seed": args.seed,
        "ode_steps": args.steps,
        "max_steps": budget,
        "replan_actions": min(REPLAN_ACTIONS, policy.control_horizon),
        "goal_samples": goal_counts,
        **_summarize(table),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
