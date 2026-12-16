"""Evaluate a Task WAM checkpoint or replay a local demonstration on LIBERO."""

import argparse
import csv
import json
import os
import random
from collections.abc import Callable
from contextlib import closing, nullcontext, redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Protocol, TypedDict, cast

import numpy as np
import torch

from task_wam.cadence import CONTROL_HZ
from task_wam.flow import _euler
from task_wam.policy import ObservationHistory, WAMPolicy, control_actions
from task_wam.progress import EvalProgress

if TYPE_CHECKING:
    from gymnasium.spaces import Box
    from lerobot.envs.libero import LiberoEnv
    from lerobot.processor.env_processor import LiberoProcessorStep

    class _NamedSuite(Protocol):
        name: str

    class _VideoWriter(Protocol):
        def append_data(self, frame: np.ndarray, /) -> None: ...


DATASET_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
REPLAN_ACTIONS = 2


def configure_libero() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    spec = find_spec("libero")
    if spec is None or spec.submodule_search_locations is None:
        raise SystemExit("LIBERO simulation is optional; run via uv run --extra sim scripts/eval/eval.py ...")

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


def make_env(suite: "_NamedSuite", task_id: int, seed: int, size: int = 256) -> "LiberoEnv":
    from lerobot.envs.libero import LiberoEnv

    # A reused simulator can leave reset dependent on the previous rollout.
    random.seed(seed)
    np.random.seed(seed)
    return LiberoEnv(
        suite,
        task_id,
        suite.name,
        obs_type="pixels_agent_pos",
        control_mode="relative",
        observation_height=size,
        observation_width=size,
    )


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

        writer_context = get_writer(video, fps=CONTROL_HZ)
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


def observation_fingerprint(images: torch.Tensor, state: torch.Tensor) -> str:
    digest = sha256(images.numpy().tobytes())
    digest.update(state.numpy().tobytes())
    return digest.hexdigest()


class _GoalUnavailable(Exception):
    """The oracle cannot align the current observation to its reference."""


class _RolloutResult(TypedDict):
    success: int
    steps: int
    replans: int
    total_replan_ms: float
    initial_observation_sha256: str | None
    alignment_lost: bool


def rollout_policy(
    policy: WAMPolicy,
    processor: "LiberoProcessorStep",
    env: "LiberoEnv",
    text: torch.Tensor,
    *,
    episode: int,
    seed: int,
    ode_steps: int,
    budget: int,
    video: Path | None,
    goal_samples: int = 1,
    oracle_goal: Callable[[dict, int], torch.Tensor | None] | None = None,
) -> _RolloutResult:
    model = policy.model
    world = model.world
    if world is None and (goal_samples != 1 or oracle_goal is not None):
        raise ValueError("Subgoal comparisons require a World Model")
    replan_steps = min(REPLAN_ACTIONS, policy.control_horizon)
    history = ObservationHistory(policy, replan_steps)
    action_rng, first_world_rng, extra_world_rng = (
        torch.Generator(device=policy.device).manual_seed(3 * seed + offset) for offset in range(3)
    )
    elapsed_ms = 0.0
    replans = 0
    initial = ""

    @torch.inference_mode()
    def next_actions(observation: dict, step: int) -> np.ndarray:
        nonlocal elapsed_ms, replans, initial
        start = perf_counter()
        images, state = policy_inputs(observation, processor)
        if step == 0:
            initial = observation_fingerprint(images, state)
        goal = None
        if oracle_goal is not None:
            goal = oracle_goal(observation, step)
            if goal is None:
                raise _GoalUnavailable(step)
        raw, current, proprio = history.observe(images, state, step / CONTROL_HZ)
        world_context = None
        if world is not None and goal is None and not goal_samples:
            goal = raw
        if world is not None and (goal is None or model.shared_fusion):
            world_context = world.condition(current, proprio, text)
            if goal is None:
                context = world_context
                shape = (1, world.tokens, world.channels)
                # The single and mean arms share their first draw; neither stream advances the action RNG.
                noise = torch.randn(shape, device=policy.device, dtype=torch.float32, generator=first_world_rng)
                if goal_samples > 1:
                    extra = torch.randn(
                        (goal_samples - 1, *shape[1:]),
                        device=policy.device,
                        dtype=torch.float32,
                        generator=extra_world_rng,
                    )
                    noise = torch.cat((noise, extra))
                    context = context.expand(goal_samples, -1, -1)
                prediction = _euler(world, noise, context, ode_steps)
                if goal_samples > 1:
                    prediction = prediction.mean(dim=0, keepdim=True)
                goal = prediction.reshape_as(current)

        action = model.action
        context = model.action_context(current, proprio, text, goal, world_context)
        noise = torch.randn(
            (1, action.tokens, action.channels), device=policy.device, dtype=torch.float32, generator=action_rng
        )
        chunk = _euler(action, noise, context, ode_steps)
        count = min(replan_steps, budget - step)
        actions = control_actions(chunk[0], policy.stats, model.action_hz, count).cpu().numpy()
        elapsed_ms += (perf_counter() - start) * 1000
        replans += 1
        return actions

    alignment_lost = False
    try:
        success, steps = run_episode(env, episode, seed, budget, next_actions, video)
    except _GoalUnavailable as exc:
        success, steps, alignment_lost = False, int(exc.args[0]), True
    return {
        "success": int(success),
        "steps": steps,
        "replans": replans,
        "total_replan_ms": elapsed_ms,
        "initial_observation_sha256": initial,
        "alignment_lost": alignment_lost,
    }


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
    parser.add_argument("--output", type=Path, help="Save per_episode.csv and summary.json (defaults to --video-dir)")
    args = parser.parse_args()
    if args.episodes < 1 or args.steps < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("--episodes, --steps, and --max-steps must be positive")
    if any(value is not None and value < 0 for value in (args.seed, args.task_id, args.replay_episode)):
        parser.error("--seed, --task-id, and --replay-episode must be nonnegative")

    configure_libero()
    from lerobot.envs.libero import TASK_SUITE_MAX_STEPS
    from libero.libero import benchmark

    suites = benchmark.get_benchmark_dict()

    def make_suite(name):
        with redirect_stdout(StringIO()) as messages:
            suite = suites[name]()
        for line in messages.getvalue().splitlines():
            if not line.startswith(("[info] using task orders ", "[Warning]: datasets path ")):
                print(line)
        return suite

    if args.replay_episode is not None:
        from task_wam.data import read_episode

        if args.suite is not None and args.suite not in DATASET_SUITES:
            parser.error("--replay-episode only supports the four suites in the local dataset")
        instruction, demonstration = read_episode(args.dataset, args.replay_episode)
        matches = []
        for name in (args.suite,) if args.suite else DATASET_SUITES:
            suite = make_suite(name)
            for task_id, task in enumerate(suite.tasks):
                if task.language == instruction and (args.task_id is None or task_id == args.task_id):
                    matches.append((suite, task_id))
        if len(matches) != 1:
            parser.error(f"Expected one benchmark task matching demonstration text {instruction!r}; got {len(matches)}")
        suite, task_id = matches[0]
        task_ids = (task_id,)
        max_steps = min(args.max_steps or len(demonstration), len(demonstration))
        policy = None
        print("Demonstration replay uses benchmark initial states, not the original demonstration initial state.")

        def replay_actions(observation: dict, step: int) -> np.ndarray:
            return demonstration[step:max_steps]
    else:
        from lerobot.processor.env_processor import LiberoProcessorStep

        suite = make_suite(args.suite or "libero_spatial")
        if args.task_id is not None and args.task_id >= len(suite.tasks):
            parser.error(f"--task-id must be in [0, {len(suite.tasks) - 1}] for {suite.name}")
        task_ids = range(len(suite.tasks)) if args.task_id is None else (args.task_id,)
        max_steps = args.max_steps or TASK_SUITE_MAX_STEPS[suite.name]
        print(f"LIBERO: 0/{len(task_ids) * args.episodes} completed; loading policy...", flush=True)
        policy = WAMPolicy.from_checkpoint(args.checkpoint, torch.device(args.device))
        processor = LiberoProcessorStep()

    if args.video_dir:
        args.video_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    by_task = []
    total_replans = 0
    total_replan_ms = 0.0
    suite_label = suite.name.removeprefix("libero_")
    progress = EvalProgress(len(task_ids) * args.episodes, "静态评测" if policy is not None else "示范回放")
    for task_id in task_ids:
        task = suite.get_task(task_id).language
        if policy is not None:
            text = policy.encode_task(task)
            if policy.device.type == "cuda":
                torch.cuda.synchronize(policy.device)
        successes = 0
        for episode in range(args.episodes):
            progress.start_episode(f"{suite_label}/{task_id:02d}/ep{episode:02d}")
            video = None
            if args.video_dir:
                prefix = f"replay{args.replay_episode:04d}_" if policy is None else ""
                video = args.video_dir / f"{prefix}{suite.name}_task{task_id:03d}_episode{episode:03d}.mp4"
            seed = (args.seed + episode) % 2**32
            with progress.external_write_mode() if not rows else nullcontext():
                env = make_env(suite, task_id, seed)
            with closing(env):
                if policy is None:
                    success, steps = run_episode(env, episode, seed, max_steps, replay_actions, video)
                    result: _RolloutResult = {
                        "success": int(success),
                        "steps": steps,
                        "replans": 0,
                        "total_replan_ms": 0.0,
                        "initial_observation_sha256": None,
                        "alignment_lost": False,
                    }
                else:
                    result = rollout_policy(
                        policy,
                        processor,
                        env,
                        text,
                        episode=episode,
                        seed=seed,
                        ode_steps=args.steps,
                        budget=max_steps,
                        video=video,
                    )
            successes += result["success"]
            total_replans += result["replans"]
            total_replan_ms += result["total_replan_ms"]
            rows.append(
                {
                    "task_id": task_id,
                    "task": task,
                    "episode": episode,
                    "seed": seed,
                    "video": str(video) if video else "",
                    **result,
                }
            )
            progress.finish_episode(result["success"])
        by_task.append({"task_id": task_id, "task": task, "successes": successes, "episodes": args.episodes})

    progress.close()
    successes = progress.successes
    mean_replan_ms = total_replan_ms / total_replans if total_replans else None
    success_rate = successes / len(rows)
    message = f"Success: {successes}/{len(rows)} ({success_rate:.1%})"
    if output := args.output or args.video_dir:
        output.mkdir(parents=True, exist_ok=True)
        with (output / "per_episode.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = {
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "replay_episode": args.replay_episode,
            "suite": suite.name,
            "seed": args.seed,
            "device": args.device if policy is not None else None,
            "ode_steps": args.steps if policy is not None else None,
            "max_steps": max_steps,
            "replan_actions": min(REPLAN_ACTIONS, policy.control_horizon) if policy is not None else None,
            "successes": successes,
            "episodes": len(rows),
            "success_rate": success_rate,
            "mean_replan_ms": mean_replan_ms,
            "by_task": by_task,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        message += f"; results: {output}"
    print(message)


if __name__ == "__main__":
    main()
