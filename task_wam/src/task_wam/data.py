"""Local LIBERO windows from the LeRobot v3 layout."""

import json
import random
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate, chain
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from pyarrow import ChunkedArray
from torch import Tensor
from torch.utils.data import Dataset

from .cadence import CONTROL_HZ, controls_per_action, merge_actions

_CAMERAS = ("observation.images.image", "observation.images.image2")  # Main, wrist.
_STATE = "observation.state"
_ACTION = "action"


def _layout(root: Path, *, video: bool, episode_ids: list[int] | None = None) -> tuple[dict, list[dict]]:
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
    filters = None if episode_ids is None else [("episode_index", "in", episode_ids)]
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
    actions: Tensor | None
    times: np.ndarray
    videos: tuple[tuple[Path, float], ...]
    terminal_time: float
    action_hz: int | None = None


def _frame_stride(info: dict, action_hz: int | None) -> int:
    # 原始动作每行一个控制步；只有旧 10 Hz 模型需要合并动态示范。
    if action_hz is None or action_hz == CONTROL_HZ:
        return 1
    fps = info["fps"]
    if fps not in (10, 20) or action_hz != 10:
        raise ValueError(f"Cannot sample {fps} Hz LIBERO data at {action_hz} Hz")
    return int(fps // action_hz)


def _action_offset(info: dict) -> int:
    # LIBERO-Dynamic 原始示范先执行动作再记录观测，当前观测对应下一行的指令。
    return int("dynamic.speed_mps" in info["features"])


def _load_episodes(
    root: Path,
    info: dict,
    rows: list[dict],
    tasks: dict[int, str],
    task_indices: list[int] | None,
    *,
    include_actions: bool = True,
    action_hz: int | None = None,
) -> dict[int, list[_Episode]]:
    frame_stride = _frame_stride(info, action_hz)
    offset = _action_offset(info) if include_actions else 0
    by_file: dict[Path, list[dict]] = defaultdict(list)
    for row in rows:
        by_file[_shard(root, info["data_path"], row, "data")].append(row)
    by_task: dict[int, list[_Episode]] = defaultdict(list)
    columns = ["index", "episode_index", "task_index", "timestamp", _STATE]
    if include_actions:
        columns.append(_ACTION)
    for path, group in by_file.items():
        filters: list[tuple[str, str, list[int]]] = [("episode_index", "in", [row["episode_index"] for row in group])]
        if task_indices is not None:
            filters.append(("task_index", "in", task_indices))
        table = pq.read_table(path, columns=columns, filters=filters)
        if task_indices is not None:
            present = set(table["episode_index"].unique().to_pylist())
            group = [row for row in group if row["episode_index"] in present]
            if not group:
                continue
        indices, ids, task_ids, times = (
            table[key].to_numpy() for key in ("index", "episode_index", "task_index", "timestamp")
        )
        state = torch.tensor(_matrix(table[_STATE], 8), dtype=torch.float32)
        actions = torch.tensor(_matrix(table[_ACTION], 7), dtype=torch.float32) if include_actions else None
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
            if frames.stop - frames.start <= offset:
                continue
            episode_actions = actions[frames.start + offset : frames.stop] if actions is not None else None
            if frame_stride == 2 and episode_actions is not None:
                episode_actions = merge_actions(episode_actions)
            observations = slice(frames.start, frames.stop - offset, frame_stride)
            # 动态末帧没有下一条指令，仍可作为最后一个窗口的真实未来图像。
            by_task[task].append(
                _Episode(
                    episode,
                    tasks[task],
                    state[observations],
                    episode_actions,
                    times[observations],
                    videos,
                    float(times[frames.stop - 1]),
                    action_hz,
                )
            )
    return by_task


def _history_offsets(length: int, stride: int, action_hz: int | None = None) -> tuple[int, ...]:
    if length < 1 or stride < 1:
        raise ValueError("history_length and history_stride must be positive")
    # Explicit-rate checkpoints record history stride in 20 Hz control ticks, legacy ones in dataset frames.
    if length > 1:
        stride, remainder = divmod(stride, controls_per_action(action_hz))
        if remainder:
            raise ValueError("history_stride must span whole policy actions")
    return tuple(range(-(length - 1) * stride, 1, stride))


def _window_observations(episode: _Episode, t: int, future: int | None, offsets: tuple[int, ...] = (0,)) -> dict:
    frames = [max(0, t + offset) for offset in offsets]
    history = [float(episode.times[frame]) for frame in frames]
    # Padding and an on-stride first observation can refer to the same video frame.
    times = list(dict.fromkeys(history))
    if future is not None:
        target = float(episode.times[future]) if future < len(episode.times) else episode.terminal_time
        if target != times[-1]:
            times.append(target)
    views = [_decode(path, [offset + ts for ts in times]) for path, offset in episode.videos]
    if len(offsets) == 1:
        item = {"images": torch.stack([view[0] for view in views]), "state": episode.state[t], "task": episode.task}
    else:
        decoded = dict(zip(times, zip(*views, strict=True), strict=True))
        images = torch.stack([image for ts in history for image in decoded[ts]])
        # 视频时间戳只用于解码；显式指定节拍时，历史时间按动作步计算。
        relative_times = (
            [(frame - t) / episode.action_hz for frame in frames]
            if episode.action_hz is not None
            else [ts - history[-1] for ts in history]
        )
        item = {
            "images": images.unflatten(0, (len(offsets), len(views))),
            "state": episode.state[frames],
            "task": episode.task,
            "times": torch.tensor(relative_times, dtype=torch.float32),
            "valid": torch.tensor([t + offset >= 0 for offset in offsets], dtype=torch.bool),
        }
    if future is not None:
        item["future_images"] = torch.stack([view[-1] for view in views])
    return item


class _Windows(Dataset):
    def __init__(
        self, episodes: list[_Episode], horizon: int, include_future: bool, offsets: tuple[int, ...], action_offset: int
    ):
        self.action_offset = action_offset
        self.episode_ids = tuple(episode.index for episode in episodes)
        self._episodes = episodes
        self._horizon = horizon
        self._include_future = include_future
        self._offsets = offsets
        self._ends = list(accumulate(len(episode.times) for episode in episodes))
        self._steps = torch.arange(horizon)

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
        item = _window_observations(episode, t, end if self._include_future else None, self._offsets)
        actions = cast(Tensor, episode.actions)[t:end]
        item["action_valid"] = self._steps < len(actions)
        if len(actions) < self._horizon:
            actions = torch.nn.functional.pad(actions, (0, 0, 0, self._horizon - len(actions)))
        item["actions"] = actions
        return item


class _WorldEvalWindows(Dataset):
    def __init__(
        self,
        episodes: list[_Episode],
        horizon: int,
        windows_per_episode: int,
        offsets: tuple[int, ...],
        frame_stride: int,
    ):
        self.frame_stride = frame_stride
        self._horizon = horizon
        self._offsets = offsets
        self._windows: list[tuple[_Episode, int]] = []
        for episode in episodes:
            last = len(episode.times) - horizon - 1
            count = min(windows_per_episode, last // (horizon + 1) + 1)
            # Space the inclusive [t, t+H] windows without sharing even an endpoint.
            starts = (last // 2,) if count == 1 else (i * last // (count - 1) for i in range(count))
            self._windows.extend((episode, t) for t in starts)

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, index: int) -> dict:
        episode, t = self._windows[index]
        item = _window_observations(episode, t, t + self._horizon, self._offsets)
        item.update(episode_index=episode.index, frame_index=t * self.frame_stride)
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
    *,
    history_length: int = 1,
    history_stride: int = 2,
    action_hz: int | None = None,
    stats: dict[str, Tensor] | None = None,
) -> tuple[_Windows, _Windows, dict[str, Tensor]]:
    """Split by episode within each task, optionally sharing the primary dataset's normalization."""
    if horizon < 1 or not 0 <= val_fraction < 1:
        raise ValueError("horizon must be positive and val_fraction must be in [0, 1)")
    offsets = _history_offsets(history_length, history_stride, action_hz)
    root = Path(root)
    info, rows = _layout(root, video=True)
    tasks = _task_names(root)
    if task_indices is not None and (unknown := set(task_indices) - tasks.keys()):
        raise ValueError(f"Unknown dataset task indices: {sorted(unknown)}")
    by_task = _load_episodes(root, info, rows, tasks, task_indices, action_hz=action_hz)
    train, val = [], []
    rng = random.Random(seed)
    for index in sorted(by_task):
        episodes = sorted(by_task[index], key=lambda episode: episode.index)
        rng.shuffle(episodes)
        n_val = min(len(episodes) - 1, max(1, round(len(episodes) * val_fraction))) if val_fraction else 0
        val.extend(episodes[:n_val])
        train.extend(episodes[n_val:])
    if not train:
        raise ValueError(f"No training episodes in {root}")
    train.sort(key=lambda episode: episode.index)
    val.sort(key=lambda episode: episode.index)
    if stats is None:
        state_mean, state_std = _moments(episode.state for episode in train)
        action_mean, action_std = _moments(cast(Tensor, episode.actions) for episode in train)
        stats = {"state_mean": state_mean, "state_std": state_std, "action_mean": action_mean, "action_std": action_std}
    offset = _action_offset(info)
    return (
        _Windows(train, horizon, include_future, offsets, offset),
        _Windows(val, horizon, include_future, offsets, offset),
        stats,
    )


def make_world_eval_windows(
    root: str | Path,
    episode_ids: list[int],
    horizon: int,
    windows_per_episode: int,
    *,
    history_length: int = 1,
    history_stride: int = 2,
    action_hz: int | None = None,
) -> _WorldEvalWindows:
    """Read only the recorded held-out episodes and select fixed observation windows."""
    offsets = _history_offsets(history_length, history_stride, action_hz)
    root = Path(root)
    info, rows = _layout(root, video=True, episode_ids=episode_ids)
    frame_stride = _frame_stride(info, action_hz)
    rows = [row for row in rows if row["dataset_to_index"] - row["dataset_from_index"] > horizon * frame_stride]
    if not rows or len(rows) != len(episode_ids):
        raise ValueError("Dataset must contain every selected validation episode with a complete future window")
    by_task = _load_episodes(root, info, rows, _task_names(root), None, include_actions=False, action_hz=action_hz)
    episodes = sorted(chain.from_iterable(by_task.values()), key=lambda episode: episode.index)
    return _WorldEvalWindows(episodes, horizon, windows_per_episode, offsets, frame_stride)


def read_episode(root: str | Path, episode: int) -> tuple[str, np.ndarray]:
    """Read the task and original action sequence, without opening any video files."""
    root = Path(root)
    info, rows = _layout(root, video=False, episode_ids=[episode])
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
