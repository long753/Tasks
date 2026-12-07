"""Local LIBERO windows from the LeRobot v3 layout."""

import json
import random
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from pyarrow import ChunkedArray
from torch import Tensor
from torch.utils.data import Dataset

_CAMERAS = ("observation.images.image", "observation.images.image2")  # Main, wrist.
_STATE = "observation.state"
_ACTION = "action"


def _layout(root: Path, *, video: bool, episode: int | None = None) -> tuple[dict, list[dict]]:
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError(f"Expected LeRobot v3.0 data at {root}, found {info['codebase_version']}")
    directory = root / "meta/episodes"
    files = sorted(directory.glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No episode metadata in {directory}")
    columns = ["episode_index", "dataset_from_index", "dataset_to_index", "data/chunk_index", "data/file_index"]
    if video:
        columns.extend(
            f"videos/{camera}/{field}"
            for camera in _CAMERAS
            for field in ("chunk_index", "file_index", "from_timestamp")
        )
    filters = None if episode is None else [("episode_index", "=", episode)]
    return info, pq.read_table(files, columns=columns, filters=filters).to_pylist()


def _task_names(root: Path) -> dict[int, str]:
    indices = pd.read_parquet(root / "meta/tasks.parquet", columns=["task_index"])["task_index"]
    return {index: task for task, index in indices.items()}


def _shard(root: Path, template: str, row: dict, key: str, **fields: str) -> Path:
    return root / template.format(chunk_index=row[f"{key}/chunk_index"], file_index=row[f"{key}/file_index"], **fields)


def _frame_slice(row: dict, indices: np.ndarray) -> slice:
    first, end = row["dataset_from_index"], row["dataset_to_index"]
    start = int(np.searchsorted(indices, first))
    stop = start + end - first
    if not np.array_equal(indices[start:stop], np.arange(first, end)):
        raise ValueError(f"Noncontiguous frames in episode {row['episode_index']}")
    return slice(start, stop)


def _matrix(column: ChunkedArray, dim: int) -> np.ndarray:
    array = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
    return array.flatten().to_numpy().reshape(-1, dim)


def _decode(path: Path, timestamps: list[float]) -> list[Tensor]:
    import av

    # Seek once per camera; decode through t+H without converting intervening frames to RGB.
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        time_base = cast(Fraction, stream.time_base)
        targets = [round(ts / time_base) for ts in timestamps]
        container.seek(targets[0], stream=stream, backward=True, any_frame=False)
        frames = []
        for frame in container.decode(stream):
            target = targets[len(frames)]
            if frame.pts > target:
                break
            if frame.pts == target:
                frames.append(torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1))
                if len(frames) == len(targets):
                    return frames
    raise ValueError(f"Missing video frame(s) at {timestamps} in {path}")


@dataclass(frozen=True, slots=True)
class _Episode:
    index: int
    task: str
    state: Tensor
    actions: Tensor
    times: np.ndarray
    videos: tuple[tuple[Path, float], ...]


def _load_episodes(
    root: Path, info: dict, rows: list[dict], tasks: dict[int, str], task_indices: list[int] | None
) -> dict[int, list[_Episode]]:
    by_file: dict[Path, list[dict]] = defaultdict(list)
    for row in rows:
        by_file[_shard(root, info["data_path"], row, "data")].append(row)
    by_task: dict[int, list[_Episode]] = defaultdict(list)
    for path, group in by_file.items():
        filters: list[tuple[str, str, int | list[int]]] = [
            ("episode_index", "in", [row["episode_index"] for row in group])
        ]
        if task_indices is not None:
            filters.append(("task_index", "in", task_indices))
        table = pq.read_table(
            path,
            columns=["index", "episode_index", "task_index", "timestamp", _STATE, _ACTION],
            filters=filters,
        )
        if task_indices is not None:
            present = set(table["episode_index"].unique().to_pylist())
            group = [row for row in group if row["episode_index"] in present]
            if not group:
                continue
        indices, ids, task_ids, times = (
            table[key].to_numpy() for key in ("index", "episode_index", "task_index", "timestamp")
        )
        state = torch.tensor(_matrix(table[_STATE], 8), dtype=torch.float32)
        actions = torch.tensor(_matrix(table[_ACTION], 7), dtype=torch.float32)
        for row in group:
            episode = row["episode_index"]
            frames = _frame_slice(row, indices)
            if (ids[frames] != episode).any():
                raise ValueError(f"Frame range crosses episode {episode}")
            task = int(task_ids[frames.start])
            if (task_ids[frames] != task).any():
                raise ValueError(f"Multiple tasks in LIBERO episode {episode}")
            videos = tuple(
                (
                    _shard(root, info["video_path"], row, f"videos/{camera}", video_key=camera),
                    row[f"videos/{camera}/from_timestamp"],
                )
                for camera in _CAMERAS
            )
            by_task[task].append(_Episode(episode, tasks[task], state[frames], actions[frames], times[frames], videos))
    return by_task


class _Windows(Dataset):
    def __init__(self, episodes: list[_Episode], horizon: int, include_future: bool):
        self.episode_ids = tuple(episode.index for episode in episodes)
        self._episodes = episodes
        self._horizon = horizon
        self._include_future = include_future
        self._ends = list(accumulate(len(episode.actions) - horizon for episode in episodes))

    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    def __getitem__(self, index: int) -> dict:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        slot = bisect_right(self._ends, index)
        episode = self._episodes[slot]
        t = index - (self._ends[slot - 1] if slot else 0)
        end = t + self._horizon
        times = [float(episode.times[t])]
        if self._include_future:
            times.append(float(episode.times[end]))
        views = [_decode(path, [offset + ts for ts in times]) for path, offset in episode.videos]
        item = {
            "images": torch.stack([view[0] for view in views]),
            "state": episode.state[t],
            "task": episode.task,
            "actions": episode.actions[t:end],
        }
        if self._include_future:
            item["future_images"] = torch.stack([view[1] for view in views])
        return item


def _moments(frames: Iterable[Tensor]) -> tuple[Tensor, Tensor]:
    frames = iter(frames)
    first = next(frames)
    count = len(first)
    var, mean = torch.var_mean(first, dim=0, correction=0)
    m2 = var.mul_(count)
    for values in frames:
        n = len(values)
        var, avg = torch.var_mean(values, dim=0, correction=0)
        delta = avg - mean
        total = count + n
        m2 += var * n + delta.square() * (count * n / total)
        mean += delta * (n / total)
        count = total
    return mean, m2.div_(count).sqrt_().clamp_min_(1e-6)


def make_datasets(
    root: str | Path,
    horizon: int,
    seed: int,
    val_fraction: float,
    task_indices: list[int] | None = None,
    include_future: bool = True,
) -> tuple[_Windows, _Windows, dict[str, Tensor]]:
    """Split usable episodes within each task and compute moments from train frames only."""
    if horizon < 1 or not 0 <= val_fraction < 1:
        raise ValueError("horizon must be positive and val_fraction must be in [0, 1)")
    root = Path(root)
    info, rows = _layout(root, video=True)
    tasks = _task_names(root)
    if task_indices is not None and (unknown := set(task_indices) - tasks.keys()):
        raise ValueError(f"Unknown dataset task indices: {sorted(unknown)}")
    usable = [row for row in rows if row["dataset_to_index"] - row["dataset_from_index"] > horizon]
    by_task = _load_episodes(root, info, usable, tasks, task_indices)
    train, val = [], []
    rng = random.Random(seed)
    for index in sorted(by_task):
        episodes = sorted(by_task[index], key=lambda episode: episode.index)
        rng.shuffle(episodes)
        n_val = min(len(episodes) - 1, max(1, round(len(episodes) * val_fraction))) if val_fraction else 0
        val.extend(episodes[:n_val])
        train.extend(episodes[n_val:])
    if not train:
        raise ValueError(f"No episodes with a complete horizon-{horizon} window in {root}")
    train.sort(key=lambda episode: episode.index)
    val.sort(key=lambda episode: episode.index)
    state_mean, state_std = _moments(episode.state for episode in train)
    action_mean, action_std = _moments(episode.actions for episode in train)
    stats = {"state_mean": state_mean, "state_std": state_std, "action_mean": action_mean, "action_std": action_std}
    return _Windows(train, horizon, include_future), _Windows(val, horizon, include_future), stats


def read_episode(root: str | Path, episode: int) -> tuple[str, np.ndarray]:
    """Read the task and original action sequence, without opening any video files."""
    root = Path(root)
    info, rows = _layout(root, video=False, episode=episode)
    if not rows:
        raise IndexError(f"Unknown episode {episode} in {root}")
    (row,) = rows
    table = pq.read_table(
        _shard(root, info["data_path"], row, "data"),
        columns=["index", "task_index", _ACTION],
        filters=[("episode_index", "=", episode)],
    )
    frames = _frame_slice(row, table["index"].to_numpy())
    task = table["task_index"][frames.start].as_py()
    return _task_names(root)[task], _matrix(table[_ACTION], 7)[frames].astype(np.float32, copy=True)
