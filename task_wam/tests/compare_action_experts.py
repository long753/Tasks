"""Compare the first two executed actions on paired held-out LIBERO windows."""

import argparse
import json
from itertools import chain
from pathlib import Path
from typing import cast

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from scripts.eval.eval import REPLAN_ACTIONS
from task_wam.cadence import controls_per_action, expand_actions
from task_wam.data import (
    _Episode,
    _frame_stride,
    _history_offsets,
    _layout,
    _load_episodes,
    _task_names,
    _window_observations,
)
from task_wam.flow import _euler
from task_wam.model import WAM
from task_wam.policy import control_actions, normalize_state
from task_wam.representation import Representations

PHASES = {-1: "open_switch", 0: "steady", 1: "close_switch"}
METRICS = ("translation_l2", "rotation_l2", "gripper_mae", "gripper_sign_accuracy", "goal_mse")


def _selection(
    actions: Tensor, horizon: int, regular_per_episode: int, prefix: int
) -> tuple[list[int], set[int], Tensor]:
    last = len(actions) - horizon - 1
    if last < 0:
        return [], set(), torch.zeros(len(actions), dtype=torch.int8)
    count = min(regular_per_episode, last // (horizon + 1) + 1)
    regular = {last // 2} if count == 1 else {i * last // (count - 1) for i in range(count)}
    direction = actions[:, 6].sign().to(torch.int8)
    switches = torch.zeros_like(direction)
    switches[1:] = torch.where(direction[:-1] * direction[1:] < 0, direction[1:], 0)
    # Include every gripper switch in the executed prefix when a full goal window exists.
    events = {frame - offset for frame in switches.nonzero().flatten().tolist() for offset in range(prefix)}
    return sorted(regular | {t for t in events if 0 <= t <= last}), regular, switches


class _ActionWindows(Dataset):
    def __init__(
        self, episodes: list[_Episode], horizon: int, regular_per_episode: int, offsets: tuple[int, ...], prefix: int
    ):
        self.prefix = prefix
        self.horizon = horizon
        self.offsets = offsets
        self.windows: list[tuple[_Episode, int, bool, Tensor]] = []
        for episode in episodes:
            starts, regular, switches = _selection(cast(Tensor, episode.actions), horizon, regular_per_episode, prefix)
            self.windows.extend((episode, t, t in regular, switches) for t in starts)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict:
        episode, start, regular, switches = self.windows[index]
        item = _window_observations(episode, start, start + self.horizon, self.offsets)
        end = start + self.prefix
        item.update(
            episode_index=episode.index,
            frame_index=start,
            uniform=regular,
            switches=switches[start:end],
            actions=cast(Tensor, episode.actions)[start:end],
        )
        return item


def _step_scores(prediction: Tensor, target: Tensor, goal_mse: Tensor) -> Tensor:
    error = prediction - target
    return torch.stack(
        (
            error[..., :3].norm(dim=-1),
            error[..., 3:6].norm(dim=-1),
            error[..., 6].abs(),
            prediction[..., 6].sign().eq(target[..., 6].sign()).float(),
            goal_mse[:, None].expand_as(error[..., 6]),
            prediction[..., 6],
        ),
        dim=-1,
    )


def _summarize(table: pd.DataFrame, keys: list[str]) -> list[dict]:
    groups = table.groupby(keys, sort=True)
    return groups[list(METRICS)].mean().assign(scored_actions=groups.size()).reset_index().to_dict("records")


def _check_pair(baseline: dict, candidate: dict) -> None:
    if (baseline["run_config"]["dataset"], baseline["split"]["val"]) != (
        candidate["run_config"]["dataset"],
        candidate["split"]["val"],
    ):
        raise SystemExit("The checkpoints must share the dataset and exact held-out split.")
    if any(baseline["model_config"][name] != candidate["model_config"][name] for name in ("horizon", "vision_dim")):
        raise SystemExit("The checkpoints must share horizon and latent dimensions.")
    if baseline["model_config"].get("action_hz") != candidate["model_config"].get("action_hz"):
        raise SystemExit("The checkpoints must share the action cadence.")
    if not all(torch.equal(value, candidate["stats"][name]) for name, value in baseline["stats"].items()):
        raise SystemExit("The checkpoints must share state and action normalization statistics.")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="Override the shared dataset path in the checkpoints")
    parser.add_argument("--windows-per-episode", type=int, default=4)
    parser.add_argument("--max-episodes", type=int, help="Limit the held-out split for a smoke test")
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for name in ("windows_per_episode", "max_episodes", "draws", "ode_steps", "batch_size"):
        if (value := getattr(args, name)) is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.workers < 0:
        parser.error("--workers must be nonnegative")

    paths = {"baseline": args.baseline, "candidate": args.candidate}
    checkpoints = {
        key: torch.load(path, map_location="cpu", weights_only=True, mmap=True) for key, path in paths.items()
    }
    baseline = checkpoints["baseline"]
    _check_pair(baseline, checkpoints["candidate"])
    horizon = baseline["model_config"]["horizon"]
    action_hz = baseline["model_config"].get("action_hz")
    ticks = controls_per_action(action_hz)
    prefix = REPLAN_ACTIONS // ticks
    if horizon < prefix:
        raise SystemExit("The checkpoint horizon is shorter than the executed action prefix.")
    root = args.dataset or Path(baseline["run_config"]["dataset"])
    episode_ids = baseline["split"]["val"][: args.max_episodes]
    info, rows = _layout(root, video=True, episode_ids=episode_ids)
    frame_stride = _frame_stride(info, action_hz)
    by_task = _load_episodes(root, info, rows, _task_names(root), None, action_hz=action_hz)
    episodes = sorted(chain.from_iterable(by_task.values()), key=lambda ep: ep.index)
    if [ep.index for ep in episodes] != sorted(episode_ids) or not episodes:
        raise SystemExit("The dataset must contain the selected held-out episodes.")
    models = {}
    device = torch.device(args.device)
    histories = {}
    for key, checkpoint in checkpoints.items():
        model = WAM(**checkpoint["model_config"])
        world = model.world
        if world is None:
            raise SystemExit("Both checkpoints must contain a World Model.")
        model.load_state_dict(checkpoint["model"])
        models[key] = (model.to(device).eval(), world)
        histories[key] = _history_offsets(model.history_length, model.history_stride, model.action_hz)
    # Decode the union once, even for paired checkpoints with different temporal strides.
    offsets = tuple(sorted(set(chain.from_iterable(histories.values()))))
    selections = {
        key: slice(-len(history), None)
        if history == offsets[-len(history) :]
        else torch.tensor([offsets.index(t) for t in history], device=device)
        for key, history in histories.items()
    }
    dataset = _ActionWindows(episodes, horizon, args.windows_per_episode, offsets, prefix)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(args.seed),
    )
    crossed_goals = baseline["encoders"] == checkpoints["candidate"]["encoders"] and all(
        "vision_online" not in checkpoint for checkpoint in checkpoints.values()
    )
    encoders = {
        key: Representations.from_checkpoint(checkpoint, with_target=True).to(device).eval()
        for key, checkpoint in checkpoints.items()
        if key == "baseline" or not crossed_goals
    }
    tasks = sorted({ep.task for ep in episodes})
    text_by_task = {key: dict(zip(tasks, encoder.text(tasks), strict=True)) for key, encoder in encoders.items()}
    stats = {name: value.to(device) for name, value in baseline["stats"].items()}
    world_rng = torch.Generator(device=device).manual_seed(args.seed)
    action_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    records = []
    for batch in tqdm(loader, desc="Paired first-two-action evaluation", disable=None):
        images = batch["images"].to(device, non_blocking=True)
        future_images = batch["future_images"].to(device, non_blocking=True)
        state = normalize_state(batch["state"].to(device, non_blocking=True), stats)
        if len(offsets) == 1:
            images = images.unsqueeze(1)
            state = state.unsqueeze(1)
        metadata = {name: batch[name].to(device, non_blocking=True) for name in ("times", "valid") if name in batch}
        features = {}
        for key, encoder in encoders.items():
            pixels = images if crossed_goals else images[:, selections[key]]
            features[key] = (
                encoder.images(pixels),
                encoder.future_images(future_images),
                torch.stack([text_by_task[key][task] for task in batch["task"]]),
            )
        target = batch["actions"].to(device, non_blocking=True)
        if ticks == 2:
            target = expand_actions(target)
        target = target.clamp(-1, 1)
        observations, context, true_context = {}, {}, {}
        for key, (model, world) in models.items():
            tokens, future, text = features["baseline" if crossed_goals else key]
            if model.history_length == 1:
                current, proprio = model.observe(tokens[:, -1], state[:, -1])
            else:
                selection = selections[key]
                history = tokens[:, selection] if crossed_goals else tokens
                current, proprio = model.observe(
                    history, state[:, selection], metadata["times"][:, selection], metadata["valid"][:, selection]
                )
            observations[key] = current, proprio, future, text
            context[key] = world.condition(current, proprio, text)
            true_context[key] = model.action_context(current, proprio, text, future, context[key])
        labels = list(
            zip(
                batch["episode_index"].tolist(),
                batch["frame_index"].tolist(),
                batch["task"],
                batch["uniform"].tolist(),
                batch["switches"].tolist(),
                batch["actions"][..., 6].tolist(),
                strict=True,
            )
        )
        scores, variants = [], []
        for draw in range(args.draws):
            world_noise = torch.randn(features["baseline"][1].flatten(1, 2).shape, device=device, generator=world_rng)
            action_noise = torch.randn((len(target), horizon, 7), device=device, generator=action_rng)
            generated = {
                f"wm_{key}": _euler(world, world_noise, context[key], args.ode_steps).reshape_as(observations[key][2])
                for key, (_, world) in models.items()
            }
            for key, (model, _) in models.items():
                current, proprio, future, text = observations[key]
                goal_names = ("true", *generated) if crossed_goals else ("true", f"wm_{key}")
                for goal_name in goal_names:
                    if goal_name == "true":
                        action_context = true_context[key]
                        goal_mse = future.new_zeros(len(future))
                    else:
                        goal = generated[goal_name]
                        goal_mse = (goal - future).square().flatten(1).mean(dim=-1)
                        action_context = model.action_context(current, proprio, text, goal, context[key])
                    chunk = _euler(model.action, action_noise, action_context, args.ode_steps)
                    prediction = control_actions(chunk, stats, action_hz, count=REPLAN_ACTIONS).clamp_(-1, 1)
                    scores.append(_step_scores(prediction, target, goal_mse))
                    variants.append((draw, key, goal_name))
        score_rows = torch.stack(scores).cpu().tolist()
        for (draw, expert, goal_name), variant in zip(variants, score_rows, strict=True):
            for (episode, start, task, uniform, switches, gripper), per_step in zip(labels, variant, strict=True):
                for step, values in enumerate(per_step):
                    token, tick = divmod(step, ticks)
                    records.append(
                        {
                            "episode_index": episode,
                            "frame_index": start * frame_stride,
                            "future_frame_index": (start + horizon) * frame_stride,
                            "task": task,
                            "uniform": uniform,
                            "action_step": step,
                            "phase": PHASES[switches[token] if tick == 0 else 0],
                            "draw": draw,
                            "expert": expert,
                            "goal": goal_name,
                            "gripper_target": gripper[token],
                            **dict(zip((*METRICS, "gripper_prediction"), values, strict=True)),
                        }
                    )

    table = pd.DataFrame(records)
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "per_action.csv", index=False)
    uniform = table[table["uniform"]]
    switches = table[table["phase"] != "steady"]
    keys = ["expert", "goal"]
    report = {
        "checkpoints": {
            key: {"path": str(paths[key]), "step": c["step"], **c["model_config"]} for key, c in checkpoints.items()
        },
        "encoders": {key: c["encoders"] for key, c in checkpoints.items()},
        "crossed_goals": crossed_goals,
        "dataset": str(root),
        "episode_ids": episode_ids,
        "horizon": horizon,
        "action_hz": action_hz,
        "frame_stride": frame_stride,
        "executed_actions": REPLAN_ACTIONS,
        "windows": len(dataset),
        "uniform_windows": sum(window[2] for window in dataset.windows),
        "draws": args.draws,
        "ode_steps": args.ode_steps,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": args.device,
        "uniform": _summarize(uniform, keys),
        "uniform_by_step": _summarize(uniform, [*keys, "action_step"]),
        "uniform_by_task": _summarize(uniform, [*keys, "task"]),
        "switches": _summarize(switches, [*keys, "phase"]),
        "switches_by_step": _summarize(switches, [*keys, "phase", "action_step"]),
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Evaluated {len(dataset)} windows across {len(episodes)} held-out episodes. Results: {args.output}")


if __name__ == "__main__":
    main()
