"""Train the V3 action and dual-horizon visual generation expert on LIBERO."""

import argparse
import json
import math
import os
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from time import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import BatchSampler, ConcatDataset, DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from task_wam.data import make_datasets, normalize_actions, normalize_state
from task_wam.encoders import Representations
from task_wam.flow import masked_mse
from task_wam.model import GenerationExpert, future_targets

BRANCHES = ("action", "main", "wrist")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/train.yaml"))
    parser.add_argument("--dataset", help="Override the dataset directory in the training config")
    parser.add_argument("--mix-dataset", help="Draw half of every batch from this second dataset")
    parser.add_argument("--task-index", type=int, nargs="+", help="Select dataset task indices (default: all tasks)")
    parser.add_argument("--vision-model", help="Hugging Face ID or local pretrained checkpoint directory")
    parser.add_argument("--history-length", type=int, help="Frames including current; 1 disables temporal fusion")
    parser.add_argument("--history-stride", type=int, help="History spacing in 20 Hz control ticks")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path, help="Restore all training state")
    source.add_argument("--init-from", type=Path, help="Start a new run with checkpoint weights and a new optimizer")
    parser.add_argument("--device")
    parser.add_argument("--output")
    saving = parser.add_mutually_exclusive_group()
    saving.add_argument(
        "--keep-every", type=int, help="Keep a numbered checkpoint every N steps in addition to last.pt"
    )
    saving.add_argument("--save-final-only", action="store_true", help="Write last.pt only at the end of training")
    parser.add_argument("--stop-at", type=int, help="Save and finish at this Unix timestamp, even before --steps")
    parser.add_argument("--val-batch-size", type=int, help="Single-process validation batch (default: global batch)")
    for name in ("steps", "batch-size", "workers", "val-batches", "ode-steps", "warmup-steps"):
        parser.add_argument(f"--{name}", type=int)
    for name in ("lr", "temporal-lr", "vision-lr", "ema-momentum"):
        parser.add_argument(f"--{name}", type=float)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.dataset is not None:
        config["dataset"] = args.dataset
    for name in (
        "device",
        "output",
        "steps",
        "batch_size",
        "workers",
        "val_batches",
        "ode_steps",
        "warmup_steps",
        "lr",
        "temporal_lr",
        "vision_lr",
        "ema_momentum",
    ):
        if (value := getattr(args, name)) is not None:
            config["training"][name] = value
    if args.vision_model is not None:
        config["encoders"]["vision_model"] = args.vision_model
    for key in ("history_length", "history_stride"):
        if (value := getattr(args, key)) is not None:
            config["model"][key] = value
    if min(config["model"]["history_length"], config["model"]["history_stride"]) < 1:
        parser.error("history length and stride must be positive")
    options = config["training"]
    options.setdefault("vision_lr", 0.0)
    options.setdefault("temporal_lr", options["lr"])
    if options["temporal_lr"] <= 0:
        parser.error("--temporal-lr must be positive")
    options.setdefault("ema_momentum", 0.996)
    if not (options["lr"] > 0 and options["vision_lr"] >= 0 and 0 < options["ema_momentum"] < 1):
        parser.error("--lr must be positive, --vision-lr nonnegative and --ema-momentum in (0, 1)")
    for name in ("steps", "batch_size", "val_batches", "ode_steps", "log_every", "val_every"):
        if options[name] < 1:
            parser.error(f"{name} must be positive")
    if args.val_batch_size is not None and args.val_batch_size < 1:
        parser.error("--val-batch-size must be positive")
    if args.keep_every is not None and (args.keep_every < 1 or args.keep_every % options["val_every"]):
        parser.error("--keep-every must be a positive multiple of val_every")
    if args.mix_dataset and options["batch_size"] % 2:
        parser.error("--mix-dataset requires an even batch size")
    if options["workers"] < 0:
        parser.error("workers must be nonnegative")
    if min(config["model"][k] for k in ("horizon", "main_horizon", "wrist_horizon", "depth")) < 1:
        parser.error("horizons and depth must be positive")
    return args, config


def batches(dataset, options, device, seed, *, cursor=0, rank=0, world_size=1):
    generator = torch.Generator().manual_seed(seed)
    size = options["batch_size"]
    if size % world_size:
        raise ValueError("Global batch size must be divisible by the number of processes")
    if isinstance(dataset, ConcatDataset):
        # 两个数据源各自无放回打乱；较短的数据源用完后一起进入下一轮。
        offset, total = dataset.cumulative_sizes
        half = size // 2
        if half % world_size:
            raise ValueError("Each process needs an equal number of static and dynamic samples")
        left = BatchSampler(RandomSampler(range(offset), generator=generator), half, drop_last=True)
        right = BatchSampler(RandomSampler(range(total - offset), generator=generator), half, drop_last=True)
        count = min(len(left), len(right))
        if not count:
            raise ValueError("Each mixed dataset must have at least half a batch of windows")
        sampler = (a + [offset + i for i in b] for a, b in zip(left, right))
    else:
        sampler = BatchSampler(RandomSampler(dataset, generator=generator), size, drop_last=world_size > 1)
        count = len(sampler)
        if not count:
            raise ValueError("Distributed training needs at least one full global batch")
    # 先按全局游标恢复，再交错分给各卡；每卡只解码自己的样本。
    indices = islice(sampler, cursor, None)
    local_batches = (batch[rank::world_size] for batch in indices) if world_size > 1 else indices
    workers = options["workers"]
    distributed_workers = workers and dist.is_initialized()
    return DataLoader(
        dataset,
        batch_sampler=local_batches,
        num_workers=workers,
        multiprocessing_context="forkserver" if distributed_workers else None,
        prefetch_factor=1 if distributed_workers else None,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    ), count


def shift_main_view(images, future, pad):
    """Translate the main camera by up to ±pad px, identically across one sample's history and future frames."""
    images, future = images.clone(), future.clone()
    height, width = images.shape[-2:]
    for i, (dy, dx) in enumerate(torch.randint(0, 2 * pad + 1, (len(images), 2)).tolist()):
        for frames in (images[i, ..., 0, :, :, :], future[i, :, 0]):
            padded = F.pad(frames.float(), (pad,) * 4, mode="replicate")
            frames.copy_(padded[..., dy : dy + height, dx : dx + width])
    return images, future


def lr_scale(step, options):
    """Linear warmup, then cosine decay to min_lr_ratio at the final step."""
    warmup, floor = options["warmup_steps"], options["min_lr_ratio"]
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, options["steps"] - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def encode(batch, model, encoders, stats, device, augment=None):
    pixels = batch["images"].to(device, non_blocking=True)
    future_pixels = batch["future_images"].to(device, non_blocking=True)
    if augment and augment["main_shift"]:
        pixels, future_pixels = shift_main_view(pixels, future_pixels, augment["main_shift"])
    images = encoders.images(pixels)
    times = valid = None
    if "times" in batch:
        times = batch["times"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
    state = normalize_state(batch["state"].to(device, non_blocking=True), stats)
    proprio_valid = None
    if augment:
        # 微噪声与整个本体 token 的随机遮盖，迫使策略依赖视觉闭环而非背诵坐标轨迹。
        state = state + augment["proprio_noise"] * torch.randn_like(state)
        proprio_valid = torch.rand(len(state), device=device) >= augment["proprio_dropout"]
    text = encoders.text(batch["task"])
    actions = normalize_actions(batch["actions"].to(device, non_blocking=True), stats)
    future = future_targets(encoders, future_pixels)
    action_valid = batch["action_valid"].to(device, non_blocking=True)
    future_valid = batch["future_valid"].to(device, non_blocking=True)
    current, proprio = model.observe(images, state, times, valid)
    context = model.condition(current, proprio, *text, proprio_valid)
    return context, actions, future, action_valid, future_valid, images[:, -1] if times is not None else images


class _TrainingStep(torch.nn.Module):
    """让 DDP 在同一次 forward 中跟踪在线视觉编码器与 WAM 的梯度。"""

    def __init__(self, model, encoders, stats, device, augment):
        super().__init__()
        self.model = model
        self.encoders = encoders
        self.stats = stats
        self.device = device
        self.augment = augment

    def forward(self, batch):
        context, actions, future, action_valid, future_valid, _ = encode(
            batch, self.model, self.encoders, self.stats, self.device, self.augment
        )
        sums, counts = self.model.loss_sums(context, actions, future, action_valid, future_valid)
        # 有效标签数量因轨迹末尾而异。DDP 会平均梯度，故按全局有效数折算每卡损失。
        if dist.is_initialized():
            dist.all_reduce(counts)
            sums = sums * dist.get_world_size()
        return sums / counts.clamp_min(1)


@torch.no_grad()
def _vision_reference(encoders, dataset, device, options, seed):
    loader, _ = batches(dataset, options, device, seed)
    with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
        return torch.cat(
            [
                encoders.images((batch["images"][:, -1] if "times" in batch else batch["images"]).to(device))
                for batch in islice(loader, options["val_batches"])
            ]
        )


@torch.no_grad()
def validate(model, encoders, dataset, stats, device, options, seed, *, vision_reference=None):
    model.eval()
    steps = options["ode_steps"]
    devices = [device] if device.type == "cuda" else []
    loader, _ = batches(dataset, options, device, seed)
    sums = torch.zeros(4, device=device)
    counts = torch.zeros(4, device=device)
    visual_features = []
    with torch.random.fork_rng(devices), torch.autocast(device.type, torch.bfloat16, enabled=bool(devices)):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        for batch in islice(loader, options["val_batches"]):
            context, actions, future, action_valid, future_valid, current = encode(
                batch, model, encoders, stats, device
            )
            if vision_reference is not None:
                visual_features.append(current)
            errors, valid = model.loss_sums(context, actions, future, action_valid, future_valid)
            sums[:3] += errors
            counts[:3] += valid
            # 与部署一致，只对动作积分，不使用未来图像或真实动作作为条件。
            sampled = model.sample_actions(context, steps)
            sums[3] += masked_mse(sampled, actions, action_valid) * len(actions)
            counts[3] += len(actions)
    names = ("action_fm", "main_fm", "wrist_fm", "action_sample_mse")
    scores = {
        name: total / count for name, total, count in zip(names, sums.tolist(), counts.tolist(), strict=True) if count
    }
    if vision_reference is not None:
        features = torch.cat(visual_features)
        scores.update(
            vision_variance=features.var(dim=0, correction=0).mean().item(),
            vision_reference_variance=vision_reference.var(dim=0, correction=0).mean().item(),
            vision_cosine_drift=(1 - F.cosine_similarity(features, vision_reference, dim=-1).mean()).item(),
        )
    return scores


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
        ("train", "Training FM loss", {"loss": "Total", "action": "Action", "main": "Main", "wrist": "Wrist"}),
        ("val", "Validation FM loss", {"action_fm": "Action", "main_fm": "Main", "wrist_fm": "Wrist"}),
        ("val", "Action-only sampling", {"action_sample_mse": "Normalized action MSE"}),
    )
    figure = Figure(figsize=(9, 8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(panels), sharex=True, squeeze=False)[:, 0]
    for axis, (phase, title, labels) in zip(axes, panels, strict=True):
        for name, label in labels.items():
            points = [(step, row[name]) for step, row in ordered[phase] if name in row]
            if points:
                axis.plot(*zip(*points, strict=True), ".-", label=label, markersize=3, linewidth=1.2)
        axis.set(title=title, ylabel="MSE" if "action_sample_mse" in labels else "Loss")
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend()
    axes[-1].set_xlabel("Optimizer step")
    figure.savefig(metrics_path.with_name("loss_curves.png"), dpi=150)


def _step_events(step, options, expired, save_final_only):
    final = step == options["steps"] or expired
    validate_now = not expired and (final or step % options["val_every"] == 0)
    save_now = final or (validate_now and not save_final_only)
    return final, validate_now, save_now


def _deadline_reached(stop_at: int, device: torch.device) -> bool:
    expired = time() >= stop_at
    if not dist.is_initialized():
        return expired
    # All ranks must enter the final checkpoint collectives on the same step.
    flag = torch.tensor(int(expired), device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def main():
    args, config = parse_args()
    device = torch.device(config["training"]["device"])
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        return _train(args, config, device, 0, 1)
    if config["training"]["workers"]:
        # 按共享内存名称传递轨迹张量，避免全任务数据集超过 forkserver 的单次文件描述符上限。
        torch.multiprocessing.set_sharing_strategy("file_system")
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        _train(args, config, device, dist.get_rank(), world_size)
    finally:
        dist.destroy_process_group()


def _train(args, config, device, rank, world_size):
    primary = rank == 0
    options = config["training"]
    model_options = config["model"]
    encoder_config = config["encoders"]
    output = Path(options["output"])
    path = output / "last.pt"
    if path.exists() and args.resume is None:
        raise SystemExit(f"{path} already exists; set --output or --resume.")
    if primary:
        size = options["batch_size"]
        print(f"训练进程: {world_size} | 全局 batch: {size} | 每进程: {size // world_size}", flush=True)
    seed = config["seed"]
    torch.manual_seed(seed)

    # 保留轨迹末尾的动作，两个未来视角按各自的预测跨度判断是否有效。
    def load_windows(root, stats=None):
        return make_datasets(
            root,
            model_options["horizon"],
            seed,
            config["val_fraction"],
            (model_options["main_horizon"], model_options["wrist_horizon"]),
            task_indices=args.task_index,
            history_length=model_options["history_length"],
            history_stride=model_options["history_stride"],
            stats=stats,
        )

    train, val, stats = load_windows(config["dataset"])
    if not len(val):
        raise SystemExit("No held-out windows; reserve at least one validation episode.")
    split = {"train": list(train.episode_ids), "val": list(val.episode_ids)}

    # 训练时用 EMA 骨干产生未来视觉标签，文本编码器始终冻结。
    encoders = Representations(**encoder_config).to(device).eval()
    model_config = dict(model_options, vision_dim=encoders.image_dim, text_dim=encoders.text_dim)
    model = GenerationExpert(**model_config).to(device)
    weights = torch.tensor([options[f"{name}_weight"] for name in BRANCHES], device=device)
    tune_vision = options["vision_lr"] > 0
    visual_training = {name: options[name] for name in ("vision_lr", "ema_momentum")} if tune_vision else None
    run_config = {"seed": seed, "batch_size": options["batch_size"], "dataset": config["dataset"]}
    if train.action_offset:
        run_config["action_offset"] = train.action_offset
    if args.mix_dataset:
        other_train, other_val, _ = load_windows(args.mix_dataset, stats)
        run_config["mix_dataset"] = args.mix_dataset
        run_config["mix_action_offset"] = other_train.action_offset
        split.update(mix_train=list(other_train.episode_ids), mix_val=list(other_val.episode_ids))
        train = ConcatDataset([train, other_train])
        val = ConcatDataset([val, other_val])

    source = args.resume or args.init_from
    checkpoint = torch.load(source, map_location="cpu", weights_only=True, mmap=True) if source else None
    if checkpoint is not None:
        saved_model = {k: v for k, v in checkpoint["model_config"].items() if k != "action_hz"}
        saved_encoders = {k: v for k, v in checkpoint["encoders"].items() if k != "joint_views"}
        if checkpoint["encoders"].get("joint_views") or (model_config, encoder_config) != (saved_model, saved_encoders):
            raise SystemExit("V3 training requires a matching V3 model and encoder checkpoint.")
        same_dataset = run_config["dataset"] == checkpoint["run_config"]["dataset"]
        if args.resume is not None and (not same_dataset or split != checkpoint["split"]):
            raise SystemExit("Resume requires the original dataset and episode split.")
        model.load_state_dict(checkpoint["model"])
        # 混合训练沿用主数据集的归一化，两个来源使用同一套动作和状态坐标。
        if (
            same_dataset
            and run_config.get("action_offset") == checkpoint["run_config"].get("action_offset")
            and all(split[key] == checkpoint["split"][key] for key in ("train", "val"))
        ):
            stats = checkpoint["stats"]

    # 先缓存原始预训练特征，后续验证只比较在线编码器，不再反复加载参考模型。
    val_options = dict(options, batch_size=args.val_batch_size or options["batch_size"])
    vision_reference = _vision_reference(encoders, val, device, val_options, seed) if primary and tune_vision else None
    if checkpoint is not None:
        encoders.load_vision(checkpoint, with_target=tune_vision)
    save_vision = tune_vision or (checkpoint is not None and "vision_online" in checkpoint)
    base = [p for name, p in model.named_parameters() if not name.startswith("temporal.")]
    groups = [{"params": base, "lr": options["lr"]}]
    if model.temporal is not None:
        groups.append({"params": list(model.temporal.parameters()), "lr": options["temporal_lr"]})
    if tune_vision:
        if encoders.target_vision is None:
            encoders.init_target()
        encoders.vision.requires_grad_(True)
        groups.append({"params": list(encoders.vision.parameters()), "lr": options["vision_lr"]})
    optimizer = torch.optim.AdamW(groups)
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    device_stats = {key: value.to(device) for key, value in stats.items()}
    augment = {name: options[name] for name in ("main_shift", "proprio_noise", "proprio_dropout")}
    training_step = _TrainingStep(model, encoders, device_stats, device, augment)
    if world_size > 1:
        training_step = DistributedDataParallel(
            training_step,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
            static_graph=True,
            gradient_as_bucket_view=True,
        )

    # 续训恢复优化器、步数、采样和 EMA；--init-from 则从第 0 步开始。
    saved_rng = None
    step = epoch = cursor = 0
    if args.resume is not None and checkpoint is not None:
        if (run_config, visual_training) != (checkpoint["run_config"], checkpoint.get("visual_training")):
            raise SystemExit("Resume requires the same datasets, seed, batch size and visual training settings.")
        optimizer.load_state_dict(checkpoint["optimizer"])
        step, epoch, cursor = (checkpoint[key] for key in ("step", "epoch", "cursor"))
        if primary:
            saved_rng = checkpoint["rng"], checkpoint["cuda_rng"]
        elif rank <= len(checkpoint.get("worker_rng", [])):
            saved_rng = checkpoint["worker_rng"][rank - 1]
    # 所有进程共享采样顺序，但 Flow Matching 的噪声流相互独立。
    if saved_rng is not None:
        torch.set_rng_state(saved_rng[0])
        if device.type == "cuda" and saved_rng[1] is not None:
            torch.cuda.set_rng_state(saved_rng[1], device)
    elif not primary:
        torch.manual_seed(seed + rank + step * world_size)
    initialized_from = str(args.init_from) if args.init_from else (checkpoint or {}).get("initialized_from")
    if primary:
        output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.jsonl"

    with (
        (
            SummaryWriter(
                log_dir=str(output / "tensorboard"),
                purge_step=step + 1 if args.resume is not None else None,
                flush_secs=10,
            )
            if primary
            else nullcontext()
        ) as writer,
        tqdm(
            total=options["steps"],
            initial=step,
            desc="训练进度",
            unit="step",
            dynamic_ncols=True,
            disable=None if primary else True,
        ) as progress,
    ):

        def log(step, phase, **metrics):
            assert writer is not None
            line = json.dumps({"step": step, "phase": phase, **metrics})
            with tqdm.external_write_mode():
                print(line, flush=True)
            with metrics_path.open("a") as stream:
                stream.write(line + "\n")
            for name, value in metrics.items():
                writer.add_scalar(f"{phase}/{name}", value, step)

        final = step >= options["steps"]
        while not final:
            loader, n_batches = batches(
                train, options, device, seed + epoch, cursor=cursor, rank=rank, world_size=world_size
            )
            model.train()
            for batch in islice(loader, options["steps"] - step):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                    losses = training_step(batch)
                    total = torch.dot(weights, losses)
                total.backward()
                scale = lr_scale(step, options)
                for group, base in zip(optimizer.param_groups, base_lrs, strict=True):
                    group["lr"] = base * scale
                optimizer.step()
                if tune_vision:
                    encoders.update_target(options["ema_momentum"])
                step += 1
                cursor += 1
                progress.update()
                expired = args.stop_at is not None and step % 10 == 0 and _deadline_reached(args.stop_at, device)
                final, validate_now, save_now = _step_events(step, options, expired, args.save_final_only)
                if step == 1 or step % options["log_every"] == 0 or final:
                    values = losses.detach()
                    if world_size > 1:
                        dist.reduce(values, dst=0)
                    if primary:
                        averages = values / world_size
                        metrics = dict(zip(BRANCHES, averages.tolist(), strict=True))
                        log(step, "train", loss=weights.dot(averages).item(), lr=base_lrs[0] * scale, **metrics)

                if validate_now and primary:
                    scores = validate(
                        model, encoders, val, device_stats, device, val_options, seed, vision_reference=vision_reference
                    )
                    log(step, "val", **scores)
                    model.train()
                if validate_now and not save_now and world_size > 1:
                    dist.barrier()
                if save_now:
                    rng = torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None
                    states = [None] * world_size if primary else None
                    if world_size > 1:
                        dist.gather_object(rng, states, dst=0)
                        if not primary:
                            dist.barrier()
                            if final:
                                break
                            continue
                    if expired:
                        print(f"达到时间预算，跳过本轮验证并保存第 {step} 步检查点。", flush=True)
                    pending = path.with_suffix(".tmp")
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "model_config": model_config,
                            "encoders": encoder_config,
                            **({"vision_online": encoders.vision.state_dict()} if save_vision else {}),
                            **(
                                {"vision_target": encoders.target_vision.state_dict()}
                                if encoders.target_vision is not None
                                else {}
                            ),
                            "visual_training": visual_training,
                            "initialized_from": initialized_from,
                            "stats": stats,
                            "optimizer": optimizer.state_dict(),
                            "step": step,
                            "split": split,
                            "epoch": epoch + (cursor == n_batches),
                            "cursor": cursor % n_batches,
                            "run_config": run_config,
                            "rng": rng[0],
                            "cuda_rng": rng[1],
                            "worker_rng": states[1:] if states else [],
                        },
                        pending,
                    )
                    pending.replace(path)
                    if args.keep_every and step % args.keep_every == 0:
                        # last.pt 通过原子替换更新，硬链接保留当时的完整检查点，无需重复写盘。
                        (output / f"step_{step}.pt").hardlink_to(path)
                    if world_size > 1:
                        dist.barrier()
                    if final:
                        break
            epoch += 1
            cursor = 0

    if primary and metrics_path.is_file():
        _save_loss_curves(metrics_path)


if __name__ == "__main__":
    main()
