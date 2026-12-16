"""Test the Action Expert with real future frames from successful Spatial replays."""

import argparse
import json
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor

from scripts.eval.eval import (
    REPLAN_ACTIONS,
    _camera_views,
    configure_libero,
    make_env,
    observation_fingerprint,
    policy_inputs,
    rollout_policy,
)
from task_wam.cadence import CONTROL_HZ, expand_actions
from task_wam.data import _layout, _load_episodes, _task_names, _window_observations
from task_wam.policy import WAMPolicy
from tests.compare_world_goals import _summarize

if TYPE_CHECKING:
    from gymnasium.spaces import Box
    from lerobot.envs.libero import LiberoEnv
    from lerobot.processor.env_processor import LiberoProcessorStep

    from scripts.eval.eval import _VideoWriter

SUITE = "libero_spatial"
SCALES = np.array([0.075, 0.06, 0.02])  # EEF, target bowl, gripper aperture (meters).
LOOKAHEAD = 12


@dataclass
class _Reference:
    positions: np.ndarray
    frames: list[np.ndarray]
    initial_hash: str


def _pose(env: "LiberoEnv", observation: dict) -> np.ndarray:
    robot = observation["robot_state"]
    task = env._env.env
    bowl = task.sim.data.body_xpos[task.obj_body_id["akita_black_bowl_1"]]
    return np.r_[robot["eef"]["pos"], bowl, np.ptp(robot["gripper"]["qpos"])]


def _describe(images: Tensor) -> Tensor:
    return F.adaptive_avg_pool2d(images.float(), (24, 24)).flatten().div_(255)


def _replay(
    make_env: Callable[[int], "LiberoEnv"],
    processor: "LiberoProcessorStep",
    episode: int,
    seed: int,
    actions: np.ndarray,
    *,
    capture: bool,
) -> tuple[int, _Reference | None]:
    with closing(make_env(256 if capture else 16)) as env:
        torch.manual_seed(seed)
        env.init_state_id = episode
        observation, _ = env.reset(seed=seed)
        positions, frames = [], []
        initial_hash = ""

        def record() -> None:
            positions.append(_pose(env, observation))
            frames.append(np.stack(_camera_views(observation)))

        if capture:
            initial_hash = observation_fingerprint(*policy_inputs(observation, processor))
            record()
        action_space = cast("Box", env.action_space)
        for step, action in enumerate(np.clip(actions, action_space.low, action_space.high), start=1):
            # Use the same simulator step and success check without LeRobot's terminal auto-reset.
            raw, _, done, _ = env._env.step(action)
            if capture:
                observation = env._format_raw_obs(raw)
                record()
            if env._env.check_success():
                if capture:
                    return step, _Reference(np.stack(positions), frames, initial_hash)
                return step, None
            if done:
                break
    return 0, None


class _OracleGoal:
    def __init__(self, policy: WAMPolicy, env: "LiberoEnv", reference: _Reference):
        self.policy = policy
        self.env = env
        self.reference = reference
        self.horizon = policy.control_horizon
        self.cursor = 0
        self.cache: dict[int, Tensor] = {}
        self.trace: list[dict] = []

    def __call__(self, observation: dict, step: int) -> Tensor | None:
        poses = self.reference.positions
        stop = self.cursor + (LOOKAHEAD + 1 if step else 1)
        delta = poses[self.cursor : stop] - _pose(self.env, observation)
        errors = np.column_stack(
            (np.linalg.norm(delta[:, :3], axis=1), np.linalg.norm(delta[:, 3:6], axis=1), abs(delta[:, 6]))
        )
        scaled = errors / SCALES
        cost = (scaled**2).sum(axis=1)
        valid = (scaled <= 1).all(axis=1)
        aligned = bool(valid.any())
        best = int(np.argmin(np.where(valid, cost, np.inf) if aligned else cost))
        match = self.cursor + best
        goal = min(match + self.horizon, len(poses) - 1)
        self.trace.append(
            {
                "step": step,
                "aligned": aligned,
                "reference_frame": match,
                "goal_frame": goal if aligned else None,
                "eef_error_m": errors[best, 0],
                "bowl_error_m": errors[best, 1],
                "gripper_error_m": errors[best, 2],
            }
        )
        if not aligned:
            return None
        self.cursor = match
        if goal not in self.cache:
            pixels = torch.from_numpy(self.reference.frames[goal]).permute(0, 3, 1, 2)[None]
            self.cache[goal] = self.policy.encoders.future_images(pixels.to(self.policy.device))
        return self.cache[goal]


def _save_video(path: Path, frames: list[np.ndarray]) -> None:
    from imageio.v2 import get_writer

    with get_writer(path, fps=CONTROL_HZ) as writer:
        for main, wrist in frames:
            cast("_VideoWriter", writer).append_data(np.concatenate((main, wrist), axis=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="Defaults to the checkpoint dataset")
    parser.add_argument("--task-id", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--episodes", type=int, default=2, help="Number of benchmark starts per task")
    parser.add_argument("--steps", type=int, default=8, help="Euler steps per flow")
    parser.add_argument("--max-candidates", type=int, default=6, help="Held-out demonstrations to try per start")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--videos", action="store_true", help="Save paired rollouts and successful reference replay videos"
    )
    args = parser.parse_args()
    if min(args.episodes, args.steps, args.max_candidates) < 1 or args.seed < 0:
        parser.error("episodes, steps and max-candidates must be positive; seed must be nonnegative")
    if any(not 0 <= task_id < 10 for task_id in args.task_id):
        parser.error("Spatial task IDs must be in [0, 9]")

    configure_libero()
    from lerobot.envs.libero import TASK_SUITE_MAX_STEPS
    from lerobot.processor.env_processor import LiberoProcessorStep
    from libero.libero import benchmark

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    root = args.dataset or Path(checkpoint["run_config"]["dataset"])
    info, metadata = _layout(root, video=True, episode_ids=checkpoint["split"]["val"])
    by_task = _load_episodes(root, info, metadata, _task_names(root), None)
    suite = benchmark.get_benchmark_dict()[SUITE]()
    budget = TASK_SUITE_MAX_STEPS[SUITE]
    policy = WAMPolicy.from_checkpoint(args.checkpoint, torch.device(args.device), with_target=True)
    processor = LiberoProcessorStep()
    args.output.mkdir(parents=True)
    if args.videos:
        (args.output / "videos").mkdir()
    cases, attempts, rows, trace = [], [], [], []

    for task_id in sorted(set(args.task_id)):
        task = suite.get_task(task_id).language
        demos = [demo for group in by_task.values() for demo in group if demo.task == task]
        print(f"task={task_id}: {len(demos)} held-out demonstrations", flush=True)
        demo_images = None
        if demos:
            demo_images = torch.stack([_describe(_window_observations(demo, 0, None)["images"]) for demo in demos])
        text = policy.encode_task(task)
        for episode in range(args.episodes):
            seed = (args.seed + episode) % 2**32
            new_env = partial(make_env, suite, task_id, seed)
            key = {"task_id": task_id, "task": task, "episode": episode, "seed": seed}
            prefix = args.output / "videos" / f"task{task_id:03d}_episode{episode:03d}"
            reference = None
            case = dict(**key, reference_episode=None, replay_steps=None)
            if demo_images is not None:
                with closing(new_env()) as env:
                    env.init_state_id = episode
                    initial, _ = env.reset(seed=seed)
                    images, state = policy_inputs(initial, processor)
                    initial_hash = observation_fingerprint(images, state)
                distances = (demo_images - _describe(images[0])).square().mean(dim=1)
                for index in distances.argsort()[: args.max_candidates].tolist():
                    demo = demos[index]
                    commands = cast(Tensor, demo.actions)
                    if policy.model.action_hz == 10 and info["fps"] == 10:
                        commands = expand_actions(commands[: (budget + 1) // 2])
                    actions = commands[:budget].numpy()
                    probe_steps, _ = _replay(new_env, processor, episode, seed, actions, capture=False)
                    steps = 0
                    if probe_steps:
                        steps, reference = _replay(new_env, processor, episode, seed, actions, capture=True)
                    attempts.append(
                        dict(
                            **key,
                            demonstration=demo.index,
                            initial_image_mse=float(distances[index]),
                            screen_steps=probe_steps,
                            verified_steps=steps,
                        )
                    )
                    if reference is not None:
                        if reference.initial_hash != initial_hash:
                            raise RuntimeError(f"Reference and benchmark starts differ: {key}")
                        case.update(reference_episode=demo.index, replay_steps=steps)
                        break
            cases.append(case)
            if reference is None:
                print(f"task={task_id} episode={episode}: no successful reference replay", flush=True)
                continue
            if args.videos:
                _save_video(prefix.with_name(prefix.name + "_reference.mp4"), reference.frames)
            for mode in ("single", "oracle"):
                video = prefix.with_name(prefix.name + f"_{mode}.mp4") if args.videos else None
                with closing(new_env()) as env:
                    oracle = _OracleGoal(policy, env, reference) if mode == "oracle" else None
                    result = rollout_policy(
                        policy,
                        processor,
                        env,
                        text,
                        episode=episode,
                        seed=seed,
                        budget=budget,
                        goal_samples=int(mode == "single"),
                        ode_steps=args.steps,
                        video=video,
                        oracle_goal=oracle,
                    )
                if result["initial_observation_sha256"] != reference.initial_hash:
                    raise RuntimeError(f"{mode} start differs from the reference: {key}")
                if oracle is not None:
                    trace.extend(dict(**key, **event) for event in oracle.trace)
                rows.append(dict(**case, mode=mode, video=str(video) if video else "", **result))
                print(
                    f"task={task_id} episode={episode} replay={case['reference_episode']} mode={mode} "
                    f"success={result['success']} steps={result['steps']} alignment_lost={result['alignment_lost']}",
                    flush=True,
                )

    for name, records in (("cases", cases), ("replay_attempts", attempts), ("per_episode", rows), ("alignment", trace)):
        pd.DataFrame(records).to_csv(args.output / f"{name}.csv", index=False)
    summary = dict(
        checkpoint=str(args.checkpoint),
        dataset=str(root),
        suite=SUITE,
        seed=args.seed,
        ode_steps=args.steps,
        max_steps=budget,
        replan_actions=min(REPLAN_ACTIONS, policy.control_horizon),
        horizon=policy.model.action.tokens,
        action_hz=policy.model.action_hz,
        control_horizon=policy.control_horizon,
        starts_requested=len(cases),
        paired_starts=len(rows) // 2,
        reference_attempts=len(attempts),
        oracle_alignment_lost=sum(row["alignment_lost"] for row in rows),
        alignment_max_error_m=dict(zip(("eef", "bowl", "gripper"), SCALES.tolist(), strict=True)),
        alignment_lookahead=LOOKAHEAD,
        **(_summarize(pd.DataFrame(rows)) if rows else {"by_mode": {}, "by_task": [], "paired": {}}),
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Results: {args.output}", flush=True)


if __name__ == "__main__":
    main()
