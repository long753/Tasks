"""Jointly train the world model and action expert on local LIBERO demonstrations."""

import argparse
import json
from itertools import islice
from pathlib import Path
from typing import TypedDict

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import BatchSampler, DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from task_wam.data import make_datasets
from task_wam.model import WAM
from task_wam.policy import normalize_actions, normalize_state
from task_wam.representation import Representations


class _ModelConfig(TypedDict):
    mode: str
    vision_dim: int
    text_dim: int
    horizon: int
    width: int
    world_depth: int
    action_depth: int


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/train.yaml"))
    parser.add_argument("--task-index", type=int, nargs="+", help="Select dataset task indices (default: all tasks)")
    parser.add_argument("--vision-model", help="Hugging Face ID or local pretrained checkpoint directory")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--output")
    for name in ("steps", "batch-size", "workers", "val-batches", "ode-steps"):
        parser.add_argument(f"--{name}", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    for name in ("device", "output", "steps", "batch_size", "workers", "val_batches", "ode_steps"):
        if (value := getattr(args, name)) is not None:
            config["training"][name] = value
    if args.vision_model is not None:
        config["encoders"]["vision_model"] = args.vision_model
    options = config["training"]
    for name in ("steps", "batch_size", "val_batches", "ode_steps", "log_every", "val_every"):
        if options[name] < 1:
            parser.error(f"{name} must be positive")
    if options["workers"] < 0 or config["model"]["horizon"] < 1:
        parser.error("workers must be nonnegative and horizon must be positive")
    return args, config


def batches(dataset, options, device, seed, *, cursor=0):
    generator = torch.Generator().manual_seed(seed)
    sampler = BatchSampler(RandomSampler(dataset, generator=generator), options["batch_size"], drop_last=False)
    return DataLoader(
        dataset,
        batch_sampler=islice(sampler, cursor, None),
        num_workers=options["workers"],
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    ), len(sampler)


def encode(batch, encoders, stats, device):
    images = encoders.images(batch["images"].to(device, non_blocking=True))
    state = normalize_state(batch["state"].to(device, non_blocking=True), stats)
    text = encoders.text(batch["task"])
    actions = normalize_actions(batch["actions"].to(device, non_blocking=True), stats)
    future = encoders.images(batch["future_images"].to(device, non_blocking=True))
    return images, state, text, actions, future


@torch.no_grad()
def validate(model, encoders, dataset, stats, device, options, seed):
    model.eval()
    steps = options["ode_steps"]
    devices = [device] if device.type == "cuda" else []
    loader, _ = batches(dataset, options, device, seed)
    sums, counts = {}, {}
    with torch.random.fork_rng(devices), torch.autocast(device.type, torch.bfloat16, enabled=bool(devices)):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        for batch in islice(loader, options["val_batches"]):
            images, state, text, actions, future = encode(batch, encoders, stats, device)
            prediction = model.sample_future(images, state, text, steps)
            values = {
                "world_sample_mse": F.mse_loss(prediction.float(), future.float()),
                "copy_current_mse": F.mse_loss(images.float(), future.float()),
            }
            if len(actions) > 1:
                with torch.random.fork_rng(devices):
                    shuffled = model.sample_actions(images, state, text, future.roll(1, dims=0), steps)
                values["shuffled_goal_action_mse"] = F.mse_loss(shuffled.float(), actions)
            sampled = model.sample_actions(images, state, text, future, steps)
            values["teacher_goal_action_mse"] = F.mse_loss(sampled.float(), actions)
            for name, value in values.items():
                count = len(actions)
                sums[name] = sums.get(name, 0.0) + value.item() * count
                counts[name] = counts.get(name, 0) + count
    return {name: total / counts[name] for name, total in sums.items()}


def _save_loss_curves(metrics_path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    history: dict[str, dict[int, dict[str, float]]] = {"train": {}, "val": {}}
    with metrics_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            phase, step = row.pop("phase"), row.pop("step")
            history[phase][step] = row
    ordered = {phase: sorted(rows.items()) for phase, rows in history.items()}
    panels = (
        ("train", "Training FM loss", {"loss": "Total", "world": "World Model", "action": "Action Expert"}),
        (
            "val",
            "World Model validation",
            {"world_sample_mse": "Sampled future", "copy_current_mse": "Copy current"},
        ),
        (
            "val",
            "Action Expert validation",
            {"teacher_goal_action_mse": "True future goal", "shuffled_goal_action_mse": "Shuffled goal"},
        ),
    )
    figure = Figure(figsize=(9, 8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(panels), sharex=True, squeeze=False)[:, 0]
    for axis, (phase, title, labels) in zip(axes, panels, strict=True):
        for name, label in labels.items():
            points = [(step, row[name]) for step, row in ordered[phase] if name in row]
            if points:
                axis.plot(*zip(*points, strict=True), ".-", label=label, markersize=3, linewidth=1.2)
        axis.set(title=title, ylabel="Loss" if phase == "train" else "MSE")
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend()
    axes[-1].set_xlabel("Optimizer step")
    figure.savefig(metrics_path.with_name("loss_curves.png"), dpi=150)


def main():
    args, config = parse_args()
    options = config["training"]
    model_options = config["model"]
    encoder_config = config["encoders"]
    output = Path(options["output"])
    path = output / "last.pt"
    if path.exists() and args.resume is None:
        raise SystemExit(f"{path} already exists; set --output or --resume.")
    device = torch.device(options["device"])
    seed = config["seed"]
    torch.manual_seed(seed)

    # 按轨迹划分训练集和验证集；每个训练窗口都包含真实未来帧。
    train, val, stats = make_datasets(
        config["dataset"],
        model_options["horizon"],
        seed,
        config["val_fraction"],
        task_indices=args.task_index,
    )
    if not len(val):
        raise SystemExit("No held-out windows; reserve at least one validation episode.")
    split = {"train": list(train.episode_ids), "val": list(val.episode_ids)}

    # 冻结视觉和文本编码器，只更新模型的可训练参数。
    encoders = Representations(**encoder_config).to(device).eval()
    model_config: _ModelConfig = {
        "mode": "wam",
        "vision_dim": encoders.image_dim,
        "text_dim": encoders.text_dim,
        "horizon": model_options["horizon"],
        "width": model_options["width"],
        "world_depth": model_options["world_depth"],
        "action_depth": model_options["action_depth"],
    }
    model = WAM(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["lr"])
    step = epoch = cursor = 0
    run_config = {"seed": seed, "batch_size": options["batch_size"], "dataset": config["dataset"]}

    # 续训时核对配置，并恢复模型、优化器、批次位置和随机状态。
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (model_config, encoder_config, split, run_config) != (
            checkpoint["model_config"],
            checkpoint["encoders"],
            checkpoint["split"],
            checkpoint["run_config"],
        ):
            raise SystemExit("Resume requires the same model, encoders, dataset, split, seed and batch size.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        stats = checkpoint["stats"]
        step, epoch, cursor = (checkpoint[key] for key in ("step", "epoch", "cursor"))
        torch.set_rng_state(checkpoint["rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.jsonl"
    device_stats = {key: value.to(device) for key, value in stats.items()}

    with (
        SummaryWriter(
            log_dir=str(output / "tensorboard"),
            purge_step=step + 1 if args.resume is not None else None,
            flush_secs=10,
        ) as writer,
        tqdm(
            total=options["steps"],
            initial=step,
            desc="训练进度",
            unit="step",
            dynamic_ncols=True,
            disable=None,
        ) as progress,
    ):

        def log(step, phase, **metrics):
            line = json.dumps({"step": step, "phase": phase, **metrics})
            with tqdm.external_write_mode():
                print(line, flush=True)
            with metrics_path.open("a") as stream:
                stream.write(line + "\n")
            for name, value in metrics.items():
                writer.add_scalar(f"{phase}/{name}", value, step)

        while step < options["steps"]:
            loader, n_batches = batches(train, options, device, seed + epoch, cursor=cursor)
            model.train()
            for batch in islice(loader, options["steps"] - step):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                    # 动作分支始终以真实未来图像特征为条件。
                    losses = model.loss(*encode(batch, encoders, device_stats, device))
                    total = options["action_weight"] * losses["action"] + losses["world"]
                total.backward()
                optimizer.step()
                step += 1
                cursor += 1
                progress.update()
                final = step == options["steps"]
                if step == 1 or step % options["log_every"] == 0 or final:
                    log(step, "train", loss=total.item(), **{key: value.item() for key, value in losses.items()})

                # 定期验证，并通过替换临时文件保存完整的检查点。
                if step % options["val_every"] == 0 or final:
                    log(step, "val", **validate(model, encoders, val, device_stats, device, options, seed))
                    model.train()
                    pending = path.with_suffix(".tmp")
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "model_config": model_config,
                            "encoders": encoder_config,
                            "stats": stats,
                            "optimizer": optimizer.state_dict(),
                            "step": step,
                            "split": split,
                            "epoch": epoch + (cursor == n_batches),
                            "cursor": cursor % n_batches,
                            "run_config": run_config,
                            "rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                        },
                        pending,
                    )
                    pending.replace(path)
            epoch += 1
            cursor = 0

    if metrics_path.is_file():
        _save_loss_curves(metrics_path)


if __name__ == "__main__":
    main()
