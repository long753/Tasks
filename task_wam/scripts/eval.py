"""Evaluate a Task WAM checkpoint or replay a local demonstration on LIBERO."""

import argparse
import json
import os
import random
from collections.abc import Callable
from contextlib import closing, nullcontext
from importlib.util import find_spec
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import torch

if TYPE_CHECKING:
    from gymnasium.spaces import Box
    from lerobot.envs.libero import LiberoEnv
    from lerobot.processor.env_processor import LiberoProcessorStep

    class _VideoWriter(Protocol):
        def append_data(self, frame: np.ndarray, /) -> None: ...


DATASET_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
REPLAN_ACTIONS = 2


def configure_libero() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    spec = find_spec("libero")
    if spec is None or spec.submodule_search_locations is None:
        raise SystemExit("LIBERO simulation is optional; run via uv run --extra sim scripts/eval.py ...")

    # hf-libero otherwise prompts on first import, even in a noninteractive process.
    config = Path(os.environ.get("LIBERO_CONFIG_PATH", str(Path.home() / ".libero"))) / "config.yaml"
    if not config.exists():
        root = Path(next(iter(spec.submodule_search_locations))) / "libero"
        paths = {
            "benchmark_root": root,
            "bddl_files": root / "bddl_files",
            "init_states": root / "init_files",
            "datasets": root.parent / "datasets",
            "assets": root / "assets",
        }
        config.parent.mkdir(parents=True, exist_ok=True)
        try:
            with config.open("x") as stream:
                json.dump({name: str(path) for name, path in paths.items()}, stream)  # JSON is valid YAML.
        except FileExistsError:
            pass  # Another evaluator created the config.


def _camera_views(observation: dict) -> tuple[np.ndarray, np.ndarray]:
    pixels = observation["pixels"]
    # Match the LeRobot dataset orientation for both cameras.
    return pixels["image"][::-1, ::-1], pixels["image2"][::-1, ::-1]


def policy_inputs(observation: dict, processor: "LiberoProcessorStep") -> tuple[torch.Tensor, torch.Tensor]:
    views = np.stack(_camera_views(observation))
    images = torch.from_numpy(views).permute(0, 3, 1, 2).unsqueeze(0)
    robot = observation["robot_state"]
    features = processor.observation(
        {
            "observation.robot_state": {
                "eef": {key: torch.from_numpy(robot["eef"][key])[None] for key in ("pos", "quat")},
                "gripper": {"qpos": torch.from_numpy(robot["gripper"]["qpos"])[None]},
            }
        }
    )
    return images, features["observation.state"]


def run_episode(
    env: "LiberoEnv",
    init_state: int,
    seed: int,
    max_steps: int,
    next_actions: Callable[[dict, int], np.ndarray],
    video: Path | None,
) -> tuple[bool, int]:
    random.seed(seed)
    torch.manual_seed(seed)
    # LeRobot auto-resets on termination. Set the index explicitly so success never skips a benchmark state.
    env.init_state_id = init_state
    observation, _ = env.reset(seed=seed)
    action_space = cast("Box", env.action_space)
    writer_context = nullcontext()
    if video is not None:
        from imageio.v2 import get_writer

        writer_context = get_writer(video, fps=20)
    with writer_context as handle:
        writer = cast("_VideoWriter | None", handle)
        if writer is not None:
            writer.append_data(np.concatenate(_camera_views(observation), axis=1))
        step = 0
        while step < max_steps:
            actions = np.clip(next_actions(observation, step), action_space.low, action_space.high)
            for action in actions:
                observation, _, terminated, truncated, info = env.step(action)
                step += 1
                if writer is not None:
                    writer.append_data(np.concatenate(_camera_views(observation), axis=1))
                if terminated or truncated:
                    return bool(info["is_success"]), step
    return False, step


def latency(latencies: list[float]) -> str:
    return f"{mean(latencies) * 1_000:.1f}" if latencies else "n/a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--replay-episode", type=int, help="Replay actions from this local demonstration index")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/lerobot_libero"))
    parser.add_argument("--suite", choices=(*DATASET_SUITES, "libero_90"), help="Default: libero_spatial for a policy")
    parser.add_argument("--task-id", type=int, help="Default: all tasks in the selected suite for a policy")
    parser.add_argument("--episodes", type=int, default=1, help="Number of benchmark initial states per task")
    parser.add_argument("--max-steps", type=int, help="Override the suite time limit")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=8, help="Euler steps per flow")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video-dir", type=Path, help="Write one side-by-side main and wrist camera MP4 per episode")
    args = parser.parse_args()
    if args.episodes < 1 or args.steps < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("--episodes, --steps, and --max-steps must be positive")
    if any(value is not None and value < 0 for value in (args.seed, args.task_id, args.replay_episode)):
        parser.error("--seed, --task-id, and --replay-episode must be nonnegative")

    configure_libero()
    from lerobot.envs.libero import TASK_SUITE_MAX_STEPS, LiberoEnv
    from libero.libero import benchmark

    suites = benchmark.get_benchmark_dict()
    if args.replay_episode is not None:
        from task_wam.data import read_episode

        if args.suite is not None and args.suite not in DATASET_SUITES:
            parser.error("--replay-episode only supports the four suites in the local dataset")
        instruction, demonstration = read_episode(args.dataset, args.replay_episode)
        matches = []
        for name in (args.suite,) if args.suite else DATASET_SUITES:
            suite = suites[name]()
            for task_id, task in enumerate(suite.tasks):
                if task.language == instruction and (args.task_id is None or task_id == args.task_id):
                    matches.append((suite, task_id))
        if len(matches) != 1:
            parser.error(f"Expected one benchmark task matching demonstration text {instruction!r}; got {len(matches)}")
        suite, task_id = matches[0]
        task_ids = (task_id,)
        max_steps = min(args.max_steps or len(demonstration), len(demonstration))
        policy = None
        print(f"Demonstration {args.replay_episode}: benchmark initial-state replay, not an exact simulator replay.")
    else:
        from lerobot.processor.env_processor import LiberoProcessorStep

        from task_wam.policy import WAMPolicy

        suite = suites[args.suite or "libero_spatial"]()
        if args.task_id is not None and args.task_id >= len(suite.tasks):
            parser.error(f"--task-id must be in [0, {len(suite.tasks) - 1}] for {suite.name}")
        task_ids = range(len(suite.tasks)) if args.task_id is None else (args.task_id,)
        max_steps = args.max_steps or TASK_SUITE_MAX_STEPS[suite.name]
        policy = WAMPolicy.from_checkpoint(args.checkpoint, torch.device(args.device))
        processor = LiberoProcessorStep()

    if args.video_dir:
        args.video_dir.mkdir(parents=True, exist_ok=True)
    successes = 0
    all_latencies: list[float] = []
    for task_id in task_ids:
        random.seed(args.seed)
        np.random.seed(args.seed % 2**32)
        latencies: list[float] = []
        with closing(
            LiberoEnv(suite, task_id, suite.name, obs_type="pixels_agent_pos", control_mode="relative")
        ) as env:
            if policy is None:

                def next_actions(observation: dict, step: int) -> np.ndarray:
                    return demonstration[step:max_steps]
            else:
                text = policy.encode_task(env.task_description)
                if policy.device.type == "cuda":
                    torch.cuda.synchronize(policy.device)  # Exclude the one-time text encoding.

                def next_actions(
                    observation: dict, step: int, *, text: torch.Tensor = text, latencies: list[float] = latencies
                ) -> np.ndarray:
                    start = perf_counter()
                    images, state = policy_inputs(observation, processor)
                    actions = policy.plan(
                        images, state, text, steps=args.steps, count=min(REPLAN_ACTIONS, max_steps - step)
                    )
                    latencies.append(perf_counter() - start)  # plan's CPU transfer waits for the result.
                    return actions.numpy()

            for episode in range(args.episodes):
                video = None
                if args.video_dir:
                    prefix = f"replay{args.replay_episode:04d}_" if policy is None else ""
                    video = args.video_dir / f"{prefix}{suite.name}_task{task_id:03d}_episode{episode:03d}.mp4"
                before = len(latencies)
                seed = (args.seed + episode) % 2**32
                success, steps = run_episode(env, episode, seed, max_steps, next_actions, video)
                successes += success
                print(
                    f"{suite.name} task={task_id} episode={episode} success={int(success)} steps={steps} "
                    f"replan_ms={latency(latencies[before:])}" + (f" video={video}" if video else "")
                )
        all_latencies.extend(latencies)

    print(
        f"{suite.name}: {successes}/{len(task_ids) * args.episodes} successful; "
        f"mean_replan_ms={latency(all_latencies)} replans={len(all_latencies)}"
    )


if __name__ == "__main__":
    main()
