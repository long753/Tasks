"""Compare World Model predictions to copying the current visual features."""

import argparse
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from task_wam.data import make_world_eval_windows
from task_wam.model import WAM
from task_wam.policy import normalize_state
from task_wam.representation import GRID_SIZE, Representations

VIEWS = ("third_person", "wrist")
REGIONS = ("all", "high_change")
HIGH_CHANGE_TOKENS = GRID_SIZE**2 // 4
METRICS = (
    "copy_current_mse",
    "single_sample_mse",
    "mean_prediction_mse",
    "average_sample_mse",
    "sampling_variance",
    "delta_cosine",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, help="Override the dataset path recorded in the checkpoint")
    parser.add_argument("--output", type=Path, help="Default: outputs/world_eval/<run>/<checkpoint stem>")
    parser.add_argument("--windows-per-episode", type=int, default=4)
    parser.add_argument("--max-episodes", type=int, help="Limit held-out episodes for a smoke test")
    parser.add_argument("--samples", type=int, default=8, help="Independent samples per window")
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name in ("windows_per_episode", "samples", "ode_steps", "batch_size", "max_episodes"):
        if (value := getattr(args, name)) is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    return args


def _scores(current: Tensor, target: Tensor, draw: Callable[[], Tensor], samples: int) -> Tensor:
    """Return per-window scores in [batch, view, region, metric] order."""
    target_delta = target - current
    copy_error = target_delta.square().mean(dim=-1)
    prediction_sum = draw().reshape_as(target).float()
    single_error = (prediction_sum - target).square().mean(dim=-1)
    sample_error_sum = single_error.clone()
    for _ in range(samples - 1):
        prediction = draw().reshape_as(target).float()
        prediction_sum.add_(prediction)
        sample_error_sum.add_((prediction - target).square().mean(dim=-1))
    mean_prediction = prediction_sum.div_(samples)
    average_error = sample_error_sum.div_(samples)
    mean_error = (mean_prediction - target).square().mean(dim=-1)
    variance = (average_error - mean_error).clamp_min_(0)
    direction = F.cosine_similarity(mean_prediction - current, target_delta, dim=-1)

    scores = torch.stack((copy_error, single_error, mean_error, average_error, variance, direction), dim=-1)
    # Select changing tokens separately in each camera using the actual future, for scoring only.
    changing = copy_error.topk(HIGH_CHANGE_TOKENS, dim=-1).indices
    changing_scores = scores.gather(2, changing.unsqueeze(-1).expand(-1, -1, -1, len(METRICS)))
    return torch.stack((scores.mean(dim=2), changing_scores.mean(dim=2)), dim=2)


def _summarize(table: pd.DataFrame, keys: list[str]) -> list[dict]:
    groups = table.groupby(keys, sort=True)
    means = groups[list(METRICS)].mean()
    return means.assign(window_views=groups.size()).reset_index().to_dict("records")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    config = checkpoint["model_config"]
    horizon = config["horizon"]
    root = args.dataset or Path(checkpoint["run_config"]["dataset"])
    episode_ids = checkpoint["split"]["val"]
    if args.max_episodes is not None:
        episode_ids = episode_ids[: args.max_episodes]
    model = WAM(**config)
    dataset = make_world_eval_windows(
        root,
        episode_ids,
        horizon,
        args.windows_per_episode,
        history_length=model.history_length,
        history_stride=model.history_stride,
        action_hz=model.action_hz,
    )
    use_cuda = device.type == "cuda"
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=use_cuda,
        generator=torch.Generator().manual_seed(args.seed),
    )

    world = model.world
    if world is None:
        raise SystemExit("The checkpoint has no World Model.")
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    encoders = Representations.from_checkpoint(checkpoint, with_target=True).to(device).eval()
    stats = {name: checkpoint["stats"][name].to(device) for name in ("state_mean", "state_std")}
    torch.manual_seed(args.seed)
    rows = []
    with torch.inference_mode(), torch.autocast(device.type, torch.bfloat16, enabled=use_cuda):
        for batch in tqdm(loader, desc="World Model evaluation", disable=None):
            features = encoders.images(batch["images"].to(device, non_blocking=True))
            state = normalize_state(batch["state"].to(device, non_blocking=True), stats)
            text = encoders.text(batch["task"])
            if model.history_length > 1:
                current = features[:, -1]
                images, proprio = model.observe(
                    features,
                    state,
                    batch["times"].to(device, non_blocking=True),
                    batch["valid"].to(device, non_blocking=True),
                )
            else:
                current = features
                images, proprio = model.observe(features, state)
            context = world.condition(images, proprio, text)
            target = encoders.future_images(batch["future_images"].to(device, non_blocking=True))
            draw = partial(model.sample_future, context, args.ode_steps)
            scores = _scores(current, target, draw, args.samples)
            windows = zip(
                batch["episode_index"].tolist(),
                batch["frame_index"].tolist(),
                batch["task"],
                scores.cpu().tolist(),
                strict=True,
            )
            for episode, frame, task, views in windows:
                for view, regions in zip(VIEWS, views, strict=True):
                    for region, values in zip(REGIONS, regions, strict=True):
                        rows.append(
                            {
                                "episode_index": episode,
                                "frame_index": frame,
                                "future_frame_index": frame + horizon * dataset.frame_stride,
                                "task": task,
                                "view": view,
                                "region": region,
                                **dict(zip(METRICS, values, strict=True)),
                            }
                        )

    output = args.output or Path("outputs/world_eval") / args.checkpoint.parent.name / args.checkpoint.stem
    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(output / "per_window.csv", index=False)
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint["step"],
        "dataset": str(root),
        "horizon": horizon,
        "action_hz": model.action_hz,
        "frame_stride": dataset.frame_stride,
        "history_length": model.history_length,
        "history_stride": model.history_stride,
        "episode_ids": episode_ids,
        "windows": len(dataset),
        "windows_per_episode": args.windows_per_episode,
        "high_change_tokens_per_view": HIGH_CHANGE_TOKENS,
        "samples": args.samples,
        "ode_steps": args.ode_steps,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "overall": _summarize(table, ["region"]),
        "by_view": _summarize(table, ["view", "region"]),
        "by_task": _summarize(table, ["task", "region"]),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"Evaluated {len(dataset)} windows from {len(episode_ids)} held-out episodes. Results: {output}")


if __name__ == "__main__":
    main()
