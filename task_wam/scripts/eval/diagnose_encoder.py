"""Compare frozen LIBERO visual features before and after the WAM projection."""

import argparse
import random
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from task_wam.data import _layout, _load_episodes, _task_names, _window_observations
from task_wam.policy import normalize_actions
from task_wam.representation import GRID_SIZE, Representations

LAGS = (1, 2, 4, 8, 16, 32)
VIEWS = ("main", "wrist", "both")


class _Frames(Dataset):
    def __init__(self, tasks, ids, count, horizon, temporal, rng):
        self.samples = []
        self.temporal = temporal
        for task, episodes in sorted(tasks.items()):
            pool = [e for e in episodes if e.index in ids and len(e.state) >= max(horizon, 2 * max(LAGS) + 1)]
            if not pool:
                raise ValueError(f"No eligible episodes for task {task}")
            rng.shuffle(pool)
            for i in range(count):
                e = pool[i % len(pool)]
                t = int((i + rng.random()) / count * (len(e.state) - horizon + 1))
                self.samples.append((task, e, t))
        self.tasks = torch.tensor([task for task, _, _ in self.samples])
        self.states = torch.stack([e.state[t] for _, e, t in self.samples])
        self.actions = torch.stack([e.actions[t : t + horizon] for _, e, t in self.samples])
        if temporal:
            self.motion = torch.stack([
                (e.state[self._indices(e, t)[1:], :3] - e.state[t, :3]).norm(dim=-1) for _, e, t in self.samples
            ])

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _indices(e, t):
        # 末段向过去取邻帧，避免丢掉放置阶段或用重复帧填充。
        sign = 1 if t + max(LAGS) < len(e.state) else -1
        return [t, *(t + sign * lag for lag in LAGS)]

    def __getitem__(self, index):
        _, e, t = self.samples[index]
        if not self.temporal:
            return _window_observations(e, t, None)["images"].unsqueeze(0)
        indices = self._indices(e, t)
        offsets = tuple(sorted(j - t for j in indices))
        frames = _window_observations(e, t, None, offsets)["images"]
        return frames if offsets[0] == 0 else frames.flip(0)


def _extract(encoder, loaders, device, label):
    # 投影是函数式矩阵乘法。Hook 只读 DINO 输出；投影后直接用模型实际返回值。
    pooled = []

    def capture(_module, _inputs, kwargs, output):
        h, w = kwargs["pixel_values"].shape[-2:]
        ph, pw = encoder.patch_size
        grid = h // ph, w // pw
        tokens = output.last_hidden_state[:, -(grid[0] * grid[1]) :]
        patches = F.adaptive_avg_pool2d(tokens.float().transpose(1, 2).unflatten(-1, grid), GRID_SIZE)
        pooled.append(patches.flatten(2).transpose(1, 2))

    features, similarities = {}, {}
    with encoder.vision.register_forward_hook(capture, with_kwargs=True):
        for loader in loaders:
            for pixels in tqdm(loader, desc=label, mininterval=5):
                pixels = pixels.to(device, non_blocking=True)
                with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                    post = encoder.images(pixels)
                # 两侧都做逐 token 归一化，避免把 token 范数变化误认为投影损失。
                pre = F.normalize(pooled.pop(), dim=-1).unflatten(0, pixels.shape[:3])
                for stage, tokens in (("pre", pre), ("post", post)):
                    x = F.normalize(tokens.flatten(3), dim=-1)
                    features.setdefault(stage, []).append(x[:, 0].cpu())
                    if x.size(1) > 1:
                        sim = (x[:, :1] * x[:, 1:]).sum(-1)
                        similarities.setdefault(stage, []).append(sim.cpu())
    return {stage: (torch.cat(parts), torch.cat(similarities[stage])) for stage, parts in features.items()}


def _quaternion(state):
    rotation = state[..., 3:6]
    half = rotation.norm(dim=-1, keepdim=True) / 2
    return torch.cat((half.cos(), F.normalize(rotation, dim=-1) * half.sin()), -1)


def _opening(state):
    return state[..., 6] - state[..., 7]


def _probe(gram, cross, train, target, permutation):
    # 对单位长度特征做带截距的对偶 Ridge；只用训练集计算中心和拟合权重。
    mean = gram.mean(0)
    kernel = gram - mean - mean[:, None] + mean.mean()
    kernel.diagonal().add_(0.01)
    cross = cross - mean - cross.mean(1, keepdim=True) + mean.mean()
    y = torch.cat((train, train[permutation]), dim=1)
    weights = torch.linalg.solve(kernel, (y - y.mean(0)).to(gram.device))
    predictions = (cross @ weights).cpu() + y.mean(0)
    scores = {}
    for prefix, pred in zip(("", "shuffled_"), predictions.chunk(2, dim=1), strict=True):
        delta = pred - target
        cos = (_quaternion(pred) * _quaternion(target)).sum(-1).abs().clamp_max(1)
        r2 = 1 - delta.square().sum(0) / (target - target.mean(0)).square().sum(0)
        scores[prefix + "xyz_cm"] = 100 * delta[:, :3].norm(dim=1).mean().item()
        scores[prefix + "angle_deg"] = 2 * cos.acos().rad2deg().mean().item()
        scores[prefix + "gripper_mae_mm"] = 1000 * _opening(delta).abs().mean().item()
        scores[prefix + "state_r2"] = r2.mean().item()
    return scores


def _temporal(sim, motion, random_sim):
    scores = {f"cos_{lag}": float(values.mean()) for lag, values in zip(LAGS, sim.T, strict=True)}
    # 平均秩处理并列值；各间隔单独计算，区分单纯时间跨度效应和运动相关性。
    def rho(x, y):
        a = pd.Series(x.flatten().numpy()).rank()
        b = pd.Series(y.flatten().numpy()).rank()
        return a.corr(b)

    scores["cos_random_task_peer"] = random_sim.mean().item()
    scores["motion_spearman"] = rho(1 - sim, motion)
    for i, lag in enumerate(LAGS):
        scores[f"motion_spearman_{lag}"] = rho(1 - sim[:, i], motion[:, i])
    return scores


def _retrieval(cross, train, val):
    same = val.tasks[:, None] == train.tasks
    scores, neighbors = {}, {}
    for scope in ("global", "same_task"):
        sim = cross if scope == "global" else cross.masked_fill(~same, -torch.inf)
        idx = sim.topk(5).indices
        neighbors[scope] = idx
        state = train.states[idx]
        distance = (state[..., :3] - val.states[:, None, :3]).norm(dim=-1)
        grip = (_opening(state) > 0.04) == (_opening(val.states[:, None]) > 0.04)
        scores[scope + "_xyz_cm"] = 100 * distance.mean().item()
        scores[scope + "_gripper_agreement"] = grip.float().mean().item()
        scores[scope + "_action_mse"] = (train.actions[idx] - val.actions[:, None]).square().mean().item()
        if scope == "global":
            hits = same.gather(1, idx)
            scores["global_task_hit_at_5"] = hits.any(1).float().mean().item()
            scores["global_task_precision_at_5"] = hits.float().mean().item()
    return scores, neighbors


def _examples(folder, label, train, val, neighbors):
    # 每个套件固定同一个验证查询；每列上方主视角、下方腕部视角。
    for task in (0, 10, 20, 30):
        queries = (val.tasks == task).nonzero().flatten()
        if not len(queries):
            continue
        q = int(queries[len(queries) // 2])
        image = Image.new("RGB", (6 * 160, 2 * 348), "white")
        draw = ImageDraw.Draw(image)
        for row, (scope, indices) in enumerate(neighbors.items()):
            for col, index in enumerate([q, *indices[q].tolist()]):
                tid, episode, t = (train if col else val).samples[index]
                x, y = col * 160, row * 348
                draw.text((x + 2, y), f'{scope if not col else f"Top {col}"} | task {tid}', fill="black")
                kind = "train" if col else "query"
                draw.text((x + 2, y + 13), f"{kind} {episode.index}:{t}", fill="black")
                views = _window_observations(episode, t, None)["images"]
                for j, view in enumerate(views):
                    tile = Image.fromarray(view.permute(1, 2, 0).numpy()).resize((160, 160))
                    image.paste(tile, (x, y + 28 + 160 * j))
        image.save(folder / f"{label}_task{task}.jpg", quality=92)


def _measure(label, features, train, val, args):
    rng = torch.Generator().manual_seed(args.seed)
    permutation = torch.randperm(len(train), generator=rng)
    peers = torch.multinomial((val.tasks[:, None] == train.tasks).float(), 1, generator=rng)
    for stage, (x, sim) in features.items():
        grams = []
        for camera in range(2):
            z = x[:, camera].to(args.device).contiguous()
            grams.append(z @ z[: len(train)].T)
        # 每路均为单位向量，拼接后归一化的内积即两路内积均值。
        grams.append((grams[0] + grams[1]) / 2)
        for view, matrix in zip(VIEWS, grams, strict=True):
            gram, cross = matrix.split([len(train), len(val)])
            scores = _probe(gram, cross, train.states, val.states, permutation)
            cross = cross.cpu()
            temporal = sim.mean(-1) if view == "both" else sim[:, :, VIEWS.index(view)]
            scores.update(_temporal(temporal, val.motion, cross.gather(1, peers)))
            retrieval, neighbors = _retrieval(cross, train, val)
            if view == "both":
                _examples(args.output / "retrieval_examples", f"{label}_{stage}", train, val, neighbors)
            yield dict(encoder=label, stage=stage, view=view, train=len(train), val=len(val), **scores, **retrieval)


def _plots(table, output):
    from matplotlib.figure import Figure

    reports = {
        "linear_probe": ("xyz_cm", "angle_deg", "gripper_mae_mm", "state_r2"),
        "temporal_consistency": ("cosine", "motion_spearman"),
        "feature_retrieval": ("xyz_cm", "gripper_agreement", "action_mse", "global_task_hit_at_5"),
    }
    for name, metrics in reports.items():
        fig = Figure(figsize=(5 * len(metrics), 10), layout="constrained")
        axes = fig.subplots(3, len(metrics))
        for row, view in enumerate(VIEWS):
            data = table[table["view"] == view].set_index("encoder")
            for ax, metric in zip(axes[row], metrics, strict=True):
                for stage, style in (("pre", "--"), ("post", "-")):
                    part = data[data.stage == stage]
                    if metric == "cosine":
                        for i, (label, values) in enumerate(part.iterrows()):
                            series = [values[f"cos_{lag}"] for lag in LAGS] + [values.cos_random_task_peer]
                            ax.plot([*map(str, LAGS), "peer"], series, style, color=f"C{i}", label=f"{label} {stage}")
                        continue
                    prefixes = [""]
                    if name == "linear_probe":
                        prefixes.append("shuffled_")
                    if name == "feature_retrieval" and metric != "global_task_hit_at_5":
                        prefixes = ["global_", "same_task_"]
                    for i, prefix in enumerate(prefixes):
                        ax.plot(part.index, part[prefix + metric], style + "o", color=f"C{i}", label=prefix + stage)
                ax.set_title(f"{view} / {metric}")
                ax.grid(alpha=0.25)
                if not row:
                    ax.legend(fontsize=7, ncol=2)
        fig.savefig(output / f"{name}.png", dpi=130)


def _load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/encoder_diagnostics"))
    parser.add_argument("--train-per-task", type=int, default=64)
    parser.add_argument("--val-per-task", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=torch.device, default="cuda")
    parser.add_argument("--batch-size", type=int, default=16, help="Pairs of camera frames per batch")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.train_per_task < 5 or args.val_per_task < 1:
        parser.error("Top-5 requires at least 5 train samples and 1 validation sample per task")
    torch.set_num_threads(4)
    first = _load(args.checkpoint[0])
    root = Path(first["run_config"]["dataset"])
    config = first["model_config"]
    info, rows = _layout(root, video=True)
    tasks = _load_episodes(root, info, rows, _task_names(root), None, action_hz=config["action_hz"])
    split = first["split"]
    if set(split["train"]) & set(split["val"]):
        parser.error("Overlapping train and validation episodes")
    rng = random.Random(args.seed)
    loaders = []
    datasets = []
    for group, count in (("train", args.train_per_task), ("val", args.val_per_task)):
        frames = _Frames(tasks, set(split[group]), count, config["horizon"], group == "val", rng)
        frames.actions = normalize_actions(frames.actions, first["stats"])
        batch = args.batch_size if group == "train" else max(1, args.batch_size // (1 + len(LAGS)))
        datasets.append(frames)
        loaders.append(
            DataLoader(frames, batch_size=batch, num_workers=args.workers, pin_memory=args.device.type == "cuda")
        )
    train, val = datasets
    (args.output / "retrieval_examples").mkdir(exist_ok=True, parents=True)
    encoder = Representations(**first["encoders"]).to(args.device).eval()
    results = []
    for path in (None, *args.checkpoint):
        label = "DINOv3"
        if path is not None:
            checkpoint = _load(path)
            if any(checkpoint[k] != first[k] for k in ("split", "encoders", "model_config")):
                parser.error(f"{path}: incompatible splits or model configuration")
            label = str(checkpoint["step"])
            encoder.vision.load_state_dict(checkpoint["vision_online"])
        print(f"{label}: {len(train)} train / {len(val)} validation, {len(tasks)} tasks", flush=True)
        features = _extract(encoder, loaders, args.device, label)
        results.extend(_measure(label, features, train, val, args))
        del features
        table = pd.DataFrame(results)
        table.to_csv(args.output / "summary.csv", index=False)
        _plots(table, args.output)
        print(f"Saved {label} in {args.output}", flush=True)


if __name__ == "__main__":
    main()
