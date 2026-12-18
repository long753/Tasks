"""Offline feature, generalization and subgoal diagnostics for static LIBERO WAM checkpoints."""

import argparse
import json
import random
from hashlib import sha256
from itertools import islice
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from task_wam.data import _history_offsets, _layout, _load_episodes, _task_names, _window_observations
from task_wam.flow import _euler
from task_wam.model import WAM
from task_wam.policy import normalize_actions, normalize_state
from task_wam.representation import GRID_SIZE, Representations

# LeRobot task_index 的顺序不同于仿真器内部的 task_id。
SUITES = ("long", "goal", "object", "spatial")
VIEWS = ("main", "wrist")
LOSSES = ("world_fm", "action_fm", "true_goal_mse", "predicted_goal_mse")


class _Windows(Dataset):
    def __init__(self, root, checkpoint, samples, seed):
        config = checkpoint["model_config"]
        self.horizon = config["horizon"]
        self.offsets = _history_offsets(config["history_length"], config["history_stride"], config["action_hz"])
        info, rows = _layout(root, video=True)
        tasks = _load_episodes(root, info, rows, _task_names(root), None, action_hz=config["action_hz"])
        self.windows = []
        self.groups = []
        for split in ("train", "val"):
            ids = set(checkpoint["split"][split])
            for suite_id, suite in enumerate(SUITES):
                start = len(self.windows)
                for task in range(10 * suite_id, 10 * suite_id + 10):
                    episodes = [e for e in tasks[task] if e.index in ids and len(e.times) > self.horizon]
                    if not episodes:
                        continue
                    # 每个任务等权，轮流选择轨迹；沿轨迹进度分层，保证动作和未来帧完整。
                    random.Random(seed + task).shuffle(episodes)
                    for i in range(samples):
                        episode = episodes[i % len(episodes)]
                        t = int((i + 0.5) * (len(episode.times) - self.horizon) / samples)
                        self.windows.append((episode, t))
                if len(self.windows) > start:
                    self.groups.append((split, suite, start, len(self.windows)))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        episode, t = self.windows[index]
        end = t + self.horizon
        item = _window_observations(episode, t, end, self.offsets)
        item["actions"] = episode.actions[t:end]
        return item


def _feature_scores(features):
    # [N, 2, 16, D] 按视角和网格位置跨样本去均值，避免固定位置编码制造虚假方差。
    x = (features - features.mean(0)).transpose(0, 1).flatten(1, 2)
    cov = x.transpose(1, 2) @ x / x.size(1)
    values = torch.linalg.eigvalsh(cov).clamp_min_(0)
    energy = values.sum(-1)
    p = values / energy.clamp_min(1e-30)[:, None]
    rank = torch.where(energy > 0, torch.special.entr(p).sum(-1).exp(), 0)
    return rank.tolist(), values.mean(-1).tolist()


def _summarize(features, losses):
    scores = dict(zip(LOSSES, losses.mean(0).tolist(), strict=True))
    for stage, x in features.items():
        ranks, variances = _feature_scores(x)
        for view, rank, variance in zip(VIEWS, ranks, variances, strict=True):
            scores[f"{stage}_{view}_rank"] = rank
            scores[f"{stage}_{view}_variance"] = variance
    return scores


def _measure(model, encoders, stats, batch, text, args):
    device = args.device
    pixels = batch["images"].to(device, non_blocking=True)
    raw = encoders.images(pixels)
    current = raw[:, -1] if "times" in batch else raw
    state = normalize_state(batch["state"].to(device), stats)
    history = [batch[k].to(device) for k in ("times", "valid") if k in batch]
    images, proprio = model.observe(raw, state, *history)
    context = model.world.condition(images, proprio, text)
    fusion = context[:, : 2 * GRID_SIZE**2].unflatten(1, (2, GRID_SIZE**2))
    features = {"encoder": current, "temporal": images, "fusion": fusion}
    target = encoders.future_images(batch["future_images"].to(device))
    actions = normalize_actions(batch["actions"].to(device), stats)
    teacher = model.action_context(images, proprio, text, target, context)

    # 复用训练时的速度场损失。每个窗口重复独立采样，降低单次 FM 时间和噪声的影响。
    def repeat(x):
        return x.repeat_interleave(args.draws, dim=0) if args.draws > 1 else x

    context, teacher, actions = map(repeat, (context, teacher, actions))
    world_fm = model.world.loss(repeat(target.flatten(1, 2)), context)
    action_fm = model.action.loss(actions, teacher)
    future = model.sample_future(context, args.ode_steps)
    if model.shared_fusion:
        predicted = model.action.with_goal(context, future)
    else:
        predicted = model.action_context(repeat(images), repeat(proprio), repeat(text), future, context)
    # 只改变目标，两个动作分支使用相同的初始噪声。
    noise = torch.randn_like(actions)
    true_mse = F.mse_loss(_euler(model.action, noise, teacher, args.ode_steps), actions)
    pred_mse = F.mse_loss(_euler(model.action, noise, predicted, args.ode_steps), actions)
    return features, torch.stack((world_fm, action_fm, true_mse, pred_mse))


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


@torch.inference_mode()
def _evaluate(checkpoint, loader, windows, reference, args):
    device = args.device
    model = WAM(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    encoders = Representations.from_checkpoint(checkpoint, with_target=True).to(device).eval()
    stats = {k: v.to(device) for k, v in checkpoint["stats"].items()}
    results = []
    batches = iter(loader)
    tasks = sorted({e.task for e, _ in windows.windows})
    texts = dict(zip(tasks, encoders.text(tasks), strict=True))
    with tqdm(total=len(windows), desc=f"step {checkpoint['step']}", unit="window", disable=None) as progress:
        for split in ("train", "val"):
            torch.manual_seed(args.seed)
            split_features = {}
            split_losses = []
            for group, suite, start, end in windows.groups:
                if group != split:
                    continue
                features = {}
                losses = []
                for batch in islice(batches, (end - start + args.batch_size - 1) // args.batch_size):
                    text = torch.stack([texts[task] for task in batch["task"]])
                    with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                        stages, loss = _measure(model, encoders, stats, batch, text, args)
                        if reference is not None:
                            pixels = batch["images"][:, -1] if "times" in batch else batch["images"]
                            stages["pretrained"] = reference.images(pixels.to(device))
                    for name, values in stages.items():
                        features.setdefault(name, []).append(values.float().cpu())
                    losses.append(loss.float().cpu().expand(len(text), -1))
                    progress.update(len(text))
                values = {name: torch.cat(parts) for name, parts in features.items()}
                for name, x in values.items():
                    split_features.setdefault(name, []).append(x)
                errors = torch.cat(losses)
                split_losses.append(errors)
                results.append(dict(split=split, suite=suite, windows=end - start, **_summarize(values, errors)))
            pooled = {name: torch.cat(parts) for name, parts in split_features.items()}
            errors = torch.cat(split_losses)
            results.append(dict(split=split, suite="overall", windows=len(errors), **_summarize(pooled, errors)))
    return results


def _report(table, output):
    from matplotlib.figure import Figure

    table.to_csv(output / "summary.csv", index=False)
    overall = table[table.suite == "overall"]
    val = overall[overall.split == "val"]
    fig = Figure(figsize=(11, 6), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True)
    for col, view in enumerate(VIEWS):
        for row, metric in enumerate(("rank", "variance")):
            ax = axes[row, col]
            for stage in ("pretrained", "encoder", "temporal", "fusion"):
                ax.plot(val.step, val[f"{stage}_{view}_{metric}"], "o-", label=stage)
            ax.set(title=f"{view} / {metric}", xlabel="Step", ylim=(0, None))
            ax.grid(alpha=0.2)
    axes[0, 0].legend(ncol=2)
    fig.suptitle("Validation features | Effective rank and variance")
    fig.savefig(output / "feature_collapse.png", dpi=150)

    for name, metrics, title in (
        ("overfitting", LOSSES[:2], "Flow matching loss"),
        ("goal_dependency", LOSSES[2:], "Normalized action MSE"),
    ):
        fig = Figure(figsize=(14, 6), layout="constrained")
        suites = list(reversed(table.suite.unique()))
        axes = fig.subplots(2, len(suites), sharex=True, sharey="row")
        for col, suite in enumerate(suites):
            for row, metric in enumerate(metrics):
                ax = axes[row, col]
                for split in ("train", "val"):
                    data = table[(table.suite == suite) & (table.split == split)]
                    ax.plot(data.step / 1000, data[metric], "o-", label=split)
                ax.grid(alpha=0.2)
                if not col:
                    ax.set_ylabel(metric)
                if not row:
                    ax.set_title(suite)
                else:
                    ax.set_xlabel("Step (k)")
        axes[0, 0].legend()
        fig.suptitle(title)
        fig.savefig(output / f"{name}.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--windows-per-task", type=int, default=16, help="Per split")
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", type=torch.device, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.windows_per_task, args.draws, args.ode_steps, args.batch_size) < 1 or args.workers < 0:
        parser.error("Sample counts must be positive and workers nonnegative")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    first = _load(args.checkpoint[0])
    root = args.dataset or Path(first["run_config"]["dataset"])
    output = args.output or args.checkpoint[0].parent / "diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    windows = _Windows(root, first, args.windows_per_task, args.seed)
    indices = [
        list(range(i, min(i + args.batch_size, end)))
        for _, _, start, end in windows.groups
        for i in range(start, end, args.batch_size)
    ]
    loader = DataLoader(
        windows,
        batch_sampler=indices,
        num_workers=args.workers,
        pin_memory=args.device.type == "cuda",
        persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    settings = {
        "dataset": str(root),
        "seed": args.seed,
        "windows_per_task": args.windows_per_task,
        "draws": args.draws,
        "ode_steps": args.ode_steps,
        "batch_size": args.batch_size,
        "windows_sha256": sha256(str([(e.index, t) for e, t in windows.windows]).encode()).hexdigest(),
    }
    reference = Representations(**first["encoders"]).to(args.device).eval()
    rows, baseline = [], {}
    for path in args.checkpoint:
        checkpoint = first if path == args.checkpoint[0] else _load(path)
        if any(checkpoint[k] != first[k] for k in ("model_config", "encoders", "split")):
            parser.error(f"{path}: model, encoders and episode splits must match")
        step = checkpoint["step"]
        results = _evaluate(checkpoint, loader, windows, reference, args)
        for row in results:
            key = row["split"], row["suite"]
            if reference is not None:
                baseline[key] = {k: v for k, v in row.items() if k.startswith("pretrained_")}
            else:
                row.update(baseline[key])
            rows.append(dict(step=step, **row))
        reference = None
        report = {"checkpoint": str(path), "step": step, "settings": settings, "results": results}
        (output / f"step_{step}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Saved step {step} in {output}", flush=True)
    if len(args.checkpoint) > 1:
        _report(pd.DataFrame(rows).sort_values("step", kind="stable"), output)


if __name__ == "__main__":
    main()
