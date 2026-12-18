import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from task_wam import data


def _write_dataset(tmp_path, monkeypatch, tasks, specs, fps, *, dynamic=False):
    cameras = ("observation.images.image", "observation.images.image2")
    meta = tmp_path / "meta"
    episode_file = meta / "episodes/chunk-000/file-000.parquet"
    frame_file = tmp_path / "data/chunk-000/file-000.parquet"
    episode_file.parent.mkdir(parents=True)
    frame_file.parent.mkdir(parents=True)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": fps,
                "features": {"dynamic.speed_mps": {}} if dynamic else {},
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            }
        )
    )
    pd.DataFrame({"task_index": list(tasks)}, index=list(tasks.values())).to_parquet(meta / "tasks.parquet")

    rows, episode_ids, task_ids, timestamps = [], [], [], []
    starts = []
    for episode, (task_index, length) in enumerate(specs):
        start = len(episode_ids)
        starts.append(start)
        row = {
            "episode_index": episode,
            "dataset_from_index": start,
            "dataset_to_index": start + length,
            "data/chunk_index": 0,
            "data/file_index": 0,
        }
        for camera_index, camera in enumerate(cameras):
            row[f"videos/{camera}/chunk_index"] = 0
            row[f"videos/{camera}/file_index"] = 0
            row[f"videos/{camera}/from_timestamp"] = start / fps + 8 * camera_index
        rows.append(row)
        episode_ids.extend([episode] * length)
        task_ids.extend([task_index] * length)
        timestamps.extend(frame / fps for frame in range(length))
    frame_numbers = torch.arange(len(episode_ids), dtype=torch.float32)[:, None]
    states = frame_numbers * torch.arange(8)
    actions = -frame_numbers * torch.arange(1, 8)
    pq.write_table(pa.Table.from_pylist(rows), episode_file)
    pq.write_table(
        pa.table(
            {
                "index": list(range(len(episode_ids))),
                "episode_index": episode_ids,
                "task_index": task_ids,
                "timestamp": timestamps,
                "observation.state": states.tolist(),
                "action": actions.tolist(),
            }
        ),
        frame_file,
    )

    def decode_pixels(_path, times):
        return [torch.full((3, 2, 2), round(time * fps), dtype=torch.uint8) for time in times]

    monkeypatch.setattr(data, "_decode", decode_pixels)
    return starts, states, actions


def test_episode_split_and_window_alignment(tmp_path, monkeypatch):
    tasks = {4: "pick up the mug", 9: "close the drawer", 15: "turn on the stove"}
    specs = [(4, 2), (4, 3), (4, 4), (4, 5), (9, 3), (9, 4), (9, 5), (15, 3)]
    starts, states, actions = _write_dataset(tmp_path, monkeypatch, tasks, specs, fps=10)
    task, replay = data.read_episode(tmp_path, 4)
    assert task == tasks[9]
    assert replay.dtype == np.float32
    np.testing.assert_array_equal(replay, actions[starts[4] : starts[4] + 3].numpy())

    train, val, stats = data.make_datasets(tmp_path, horizon=2, seed=17, val_fraction=1 / 3)
    assert set(train.episode_ids).isdisjoint(val.episode_ids)
    assert set(train.episode_ids) | set(val.episode_ids) == set(range(len(specs)))
    assert sorted(specs[episode][0] for episode in val.episode_ids) == [4, 9]
    again, again_val, _ = data.make_datasets(tmp_path, 2, 17, 1 / 3, history_length=4)
    assert (again.episode_ids, again_val.episode_ids) == (train.episode_ids, val.episode_ids)
    for dataset in (again, again_val):
        first = dataset[0]
        start = starts[dataset.episode_ids[0]]
        torch.testing.assert_close(first["state"], states[start].expand(4, -1))
        torch.testing.assert_close(first["valid"], torch.tensor([False, False, False, True]))
        torch.testing.assert_close(first["actions"], actions[start : start + 2])

    train_frames = [frame for e in train.episode_ids for frame in range(starts[e], starts[e] + specs[e][1])]
    for name, values in (("state", states), ("action", actions)):
        train_values = values[train_frames]
        torch.testing.assert_close(stats[f"{name}_mean"], train_values.mean(0))
        torch.testing.assert_close(stats[f"{name}_std"], train_values.std(0, correction=0).clamp_min(1e-6))

    for dataset in (train, val):
        sample = 0
        for episode in dataset.episode_ids:
            task_index, length = specs[episode]
            stop = starts[episode] + length
            for start in range(starts[episode], stop):
                item = dataset[sample]
                assert item["task"] == tasks[task_index]
                torch.testing.assert_close(item["state"], states[start])
                n = min(2, stop - start)
                torch.testing.assert_close(item["actions"][:n], actions[start : start + n])
                assert item["action_valid"].tolist() == [True, n == 2]
                assert item["actions"][n:].count_nonzero() == 0
                for key, frame in (("images", start), ("future_images", min(start + 2, stop - 1))):
                    torch.testing.assert_close(
                        item[key][:, 0, 0, 0], torch.tensor([frame, frame + 80], dtype=torch.uint8)
                    )
                sample += 1
        assert sample == len(dataset)

    selected_train, selected_val, _ = data.make_datasets(tmp_path, 2, 17, 1 / 3, task_indices=[9], include_future=False)
    assert set(selected_train.episode_ids) | set(selected_val.episode_ids) == {4, 5, 6}
    assert "future_images" not in selected_train[0]

    mixed_train, mixed_val, _ = data.make_datasets(tmp_path, 2, 17, 1 / 3, task_indices=[4, 15])
    assert set(mixed_train.episode_ids) | set(mixed_val.episode_ids) == {0, 1, 2, 3, 7}

    eval_windows = data.make_world_eval_windows(tmp_path, [3, 4], horizon=1, windows_per_episode=4)
    assert [(item["episode_index"], item["frame_index"]) for item in eval_windows] == [(3, 0), (3, 3), (4, 0)]
    last_window = eval_windows[1]
    frame = starts[3] + 3
    assert last_window["images"][0, 0, 0, 0].item() == frame
    assert last_window["future_images"][0, 0, 0, 0].item() == frame + 1
    assert "actions" not in last_window

    temporal = data.make_world_eval_windows(tmp_path, [3], 1, 4, history_length=3, history_stride=1)[1]
    torch.testing.assert_close(temporal["state"], states[frame - 2 : frame + 1])
    torch.testing.assert_close(temporal["times"], torch.tensor([-0.2, -0.1, 0.0]))
    torch.testing.assert_close(temporal["future_images"], last_window["future_images"])


@pytest.mark.parametrize("fps", [10, 20])
def test_raw_controls_keep_video_indices_and_use_control_time(tmp_path, monkeypatch, fps):
    _, states, actions = _write_dataset(tmp_path, monkeypatch, {4: "place"}, [(4, 25)], fps)
    train, _, stats = data.make_datasets(tmp_path, 8, 17, 0, history_length=5, history_stride=2, action_hz=20)
    item = train[8]
    torch.testing.assert_close(item["actions"], actions[8:16])
    torch.testing.assert_close(stats["action_mean"], actions.mean(0))
    torch.testing.assert_close(item["state"], states[:9:2])
    assert item["images"][:, 0, 0, 0, 0].tolist() == [0, 2, 4, 6, 8]
    assert item["future_images"][0, 0, 0, 0] == 16
    torch.testing.assert_close(item["times"], torch.tensor([-0.4, -0.3, -0.2, -0.1, 0.0]))
    torch.testing.assert_close(train[1]["times"], torch.tensor([-0.05] * 4 + [0.0]))
    window = data.make_world_eval_windows(tmp_path, [0], 8, 1, history_length=5, action_hz=20)[0]
    torch.testing.assert_close(window["times"], item["times"])
    torch.testing.assert_close(window["future_images"], item["future_images"])
    tail = train[-2]
    assert tail["future_images"][0, 0, 0, 0] == 24
    assert tail["action_valid"].tolist() == [True, True] + [False] * 6
    torch.testing.assert_close(tail["actions"][:2], actions[-2:])


@pytest.mark.parametrize("action_hz", [10, 20])
def test_dynamic_post_action_alignment(tmp_path, monkeypatch, action_hz):
    _, states, actions = _write_dataset(tmp_path, monkeypatch, {4: "place"}, [(4, 6), (4, 1), (4, 3)], 20, dynamic=True)
    train, _, stats = data.make_datasets(tmp_path, 2, 17, 0, action_hz=action_hz)
    stride = 20 // action_hz
    first = train[0]
    torch.testing.assert_close(first["state"], states[0])
    torch.testing.assert_close(first["actions"][0, :3], actions[1 : 1 + stride, :3].sum(0))
    assert first["future_images"][0, 0, 0, 0] == 2 * stride
    last = train[4 // stride]
    torch.testing.assert_close(last["actions"][0], actions[5])
    assert last["action_valid"].tolist() == [True, False]
    assert last["future_images"][0, 0, 0, 0] == 5
    assert train[4 // stride + 1]["images"][0, 0, 0, 0] == 7
    if action_hz == 20:
        torch.testing.assert_close(stats["action_mean"], actions[[1, 2, 3, 4, 5, 8, 9]].mean(0))
        torch.testing.assert_close(stats["state_mean"], states[[0, 1, 2, 3, 4, 7, 8]].mean(0))


def test_mixed_batches_balance_and_resume():
    from torch.utils.data import ConcatDataset, TensorDataset

    from scripts.train.train import batches

    dataset = ConcatDataset([TensorDataset(torch.arange(9)), TensorDataset(torch.arange(100, 112))])
    options = {"batch_size": 4, "workers": 0}
    loader, count = batches(dataset, options, torch.device("cpu"), 42)
    rows = [batch.tolist() for (batch,) in loader]
    assert count == len(rows) == 4
    assert all(sum(i >= 100 for i in row) == 2 for row in rows)
    assert len({i for row in rows for i in row}) == 16
    resumed, _ = batches(dataset, options, torch.device("cpu"), 42, cursor=2)
    assert [batch.tolist() for (batch,) in resumed] == rows[2:]


@pytest.mark.parametrize("mixed", [False, True])
def test_distributed_batches_partition_global_order_and_resume(mixed):
    from torch.utils.data import ConcatDataset, TensorDataset

    from scripts.train.train import batches

    dataset = TensorDataset(torch.arange(19))
    if mixed:
        dataset = ConcatDataset([dataset, TensorDataset(torch.arange(100, 119))])
    options = {"batch_size": 8, "workers": 0}

    def sample(**kwargs):
        loader, count = batches(dataset, options, torch.device("cpu"), 42, **kwargs)
        return [batch.tolist() for (batch,) in loader], count

    reference, _ = sample()
    left, count = sample(rank=0, world_size=2)
    right, _ = sample(rank=1, world_size=2)
    assert len(left) == len(right) == count == (4 if mixed else 2)
    for original, a, b in zip(reference, left, right):
        assert len(a) == len(b) == 4
        assert set(a).isdisjoint(b)
        assert a == original[::2] and b == original[1::2]
        if mixed:
            assert sum(i >= 100 for i in a) == sum(i >= 100 for i in b) == 2
    assert sample(rank=1, world_size=2, cursor=1)[0] == right[1:]


@pytest.mark.parametrize("fps", [10, 20])
def test_ten_hz_windows_preserve_source_timing_and_episode_boundaries(tmp_path, monkeypatch, fps):
    stride = fps // 10
    specs = [(4, 8 * stride), (4, 12 * stride + 1), (4, 8 * stride + 1)]
    starts, states, actions = _write_dataset(tmp_path, monkeypatch, {4: "pick up the mug"}, specs, fps)
    train, _, _ = data.make_datasets(tmp_path, 8, 17, 0, history_length=5, history_stride=2, action_hz=10)
    assert train.episode_ids == (0, 1, 2)
    assert len(train) == 8 + 13 + 9
    tail = train[7]
    assert tail["action_valid"].tolist() == [True] + [False] * 7
    assert tail["future_images"][0, 0, 0, 0] == starts[1] - 1
    assert tail["actions"][0, 6] == actions[starts[1] - 1, 6]
    assert train[-1]["future_images"][0, 0, 0, 0] == len(states) - 1
    item = train[8 + 4]
    start = starts[1]
    frame = start + 4 * stride
    torch.testing.assert_close(item["state"], states[start : frame + 1 : stride])
    torch.testing.assert_close(item["times"], torch.tensor([-0.4, -0.3, -0.2, -0.1, 0.0]))
    assert item["images"][:, 0, 0, 0, 0].tolist() == list(range(start, frame + 1, stride))
    assert item["future_images"][0, 0, 0, 0] == frame + 8 * stride
    commands = actions[frame : frame + 8 * stride].reshape(8, stride, 7)
    torch.testing.assert_close(item["actions"][:, :3], commands[:, :, :3].sum(1))
    torch.testing.assert_close(item["actions"][:, 6], commands[:, -1, 6])
    next_episode = train[8 + 13]
    assert next_episode["valid"].tolist() == [False, False, False, False, True]
    assert next_episode["actions"][0, 6] == actions[starts[2] + stride - 1, 6]

    window = data.make_world_eval_windows(tmp_path, [1], 8, 1, history_length=5, action_hz=10)[0]
    assert window["frame_index"] == 2 * stride
    assert window["future_images"][0, 0, 0, 0] == start + 10 * stride
    with pytest.raises(ValueError, match="complete future window"):
        data.make_world_eval_windows(tmp_path, [0], 8, 1, action_hz=10)


def test_single_frame_episode_uses_its_own_goal_and_only_action(tmp_path, monkeypatch):
    _, _, actions = _write_dataset(tmp_path, monkeypatch, {4: "place"}, [(4, 3), (4, 1)], 10)
    train, _, _ = data.make_datasets(tmp_path, 8, 17, 0, history_length=5)
    item = train[-1]
    torch.testing.assert_close(item["future_images"], item["images"][-1])
    torch.testing.assert_close(item["actions"][0], actions[-1])
    assert item["action_valid"].tolist() == [True] + [False] * 7
    assert item["valid"].tolist() == [False] * 4 + [True]


def test_history_padding_uses_episode_start_and_recorded_times(tmp_path, monkeypatch):
    episode = data._Episode(
        index=7,
        task="pick up the mug",
        state=torch.arange(40, dtype=torch.float32).reshape(5, 8),
        actions=None,
        times=np.array([0.0, 0.08, 0.19, 0.31, 0.43]),
        videos=((tmp_path / "main.mp4", 1.0), (tmp_path / "wrist.mp4", 2.0)),
        terminal_time=0.43,
    )

    def decode_pixels(_path, times):
        assert times == sorted(set(times))
        return [torch.full((3, 2, 2), round(ts * 100), dtype=torch.uint8) for ts in times]

    monkeypatch.setattr(data, "_decode", decode_pixels)
    offsets = data._history_offsets(4, 2)
    item = data._window_observations(episode, 3, 4, offsets)
    assert item["images"].shape == (4, 2, 3, 2, 2)
    assert item["images"][:, :, 0, 0, 0].tolist() == [[100, 200], [100, 200], [108, 208], [131, 231]]
    assert item["future_images"][:, 0, 0, 0].tolist() == [143, 243]
    torch.testing.assert_close(item["state"], episode.state[[0, 0, 1, 3]])
    torch.testing.assert_close(item["times"], torch.tensor([-0.31, -0.31, -0.23, 0.0]))
    torch.testing.assert_close(item["valid"], torch.tensor([False, False, True, True]))

    aligned = data._window_observations(episode, 2, None, offsets)
    assert "future_images" not in aligned
    torch.testing.assert_close(aligned["state"], episode.state[[0, 0, 0, 2]])
    torch.testing.assert_close(aligned["valid"], torch.tensor([False, False, True, True]))
