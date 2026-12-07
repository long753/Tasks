import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from task_wam import data


def test_episode_split_and_window_alignment(tmp_path, monkeypatch):
    tasks = {4: "pick up the mug", 9: "close the drawer", 15: "turn on the stove"}
    specs = [(4, 2), (4, 3), (4, 4), (4, 5), (9, 3), (9, 4), (9, 5), (15, 3)]
    cameras = ("observation.images.image", "observation.images.image2")
    meta = tmp_path / "meta"
    episode_file = meta / "episodes/chunk-000/file-000.parquet"
    frame_file = tmp_path / "data/chunk-000/file-000.parquet"
    episode_file.parent.mkdir(parents=True)
    frame_file.parent.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0",
        "features": {},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }))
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
            row[f"videos/{camera}/from_timestamp"] = start / 10 + 8 * camera_index
        rows.append(row)
        episode_ids.extend([episode] * length)
        task_ids.extend([task_index] * length)
        timestamps.extend(frame / 10 for frame in range(length))
    frame_numbers = torch.arange(len(episode_ids), dtype=torch.float32)[:, None]
    states = frame_numbers * torch.arange(8)
    actions = -frame_numbers * torch.arange(1, 8)
    pq.write_table(pa.Table.from_pylist(rows), episode_file)
    pq.write_table(pa.table({
        "index": list(range(len(episode_ids))),
        "episode_index": episode_ids,
        "task_index": task_ids,
        "timestamp": timestamps,
        "observation.state": states.tolist(),
        "action": actions.tolist(),
    }), frame_file)

    task, replay = data.read_episode(tmp_path, 4)
    assert task == tasks[9]
    assert replay.dtype == np.float32
    np.testing.assert_array_equal(replay, actions[starts[4]:starts[4] + 3].numpy())

    def decode_pixels(_path, times):
        return [torch.full((3, 2, 2), round(time * 10), dtype=torch.uint8) for time in times]

    monkeypatch.setattr(data, "_decode", decode_pixels)
    train, val, stats = data.make_datasets(tmp_path, horizon=2, seed=17, val_fraction=1 / 3)
    assert set(train.episode_ids).isdisjoint(val.episode_ids)
    assert set(train.episode_ids) | set(val.episode_ids) == set(range(1, len(specs)))
    assert sorted(specs[episode][0] for episode in val.episode_ids) == [4, 9]
    again, again_val, _ = data.make_datasets(tmp_path, 2, 17, 1 / 3)
    assert (again.episode_ids, again_val.episode_ids) == (train.episode_ids, val.episode_ids)

    train_frames = [frame for e in train.episode_ids for frame in range(starts[e], starts[e] + specs[e][1])]
    for name, values in (("state", states), ("action", actions)):
        train_values = values[train_frames]
        torch.testing.assert_close(stats[f"{name}_mean"], train_values.mean(0))
        torch.testing.assert_close(stats[f"{name}_std"], train_values.std(0, correction=0).clamp_min(1e-6))

    for dataset in (train, val):
        sample = 0
        for episode in dataset.episode_ids:
            task_index, length = specs[episode]
            for start in range(starts[episode], starts[episode] + length - 2):
                item = dataset[sample]
                assert item["task"] == tasks[task_index]
                torch.testing.assert_close(item["state"], states[start])
                torch.testing.assert_close(item["actions"], actions[start:start + 2])
                for key, frame in (("images", start), ("future_images", start + 2)):
                    torch.testing.assert_close(item[key][:, 0, 0, 0], torch.tensor([frame, frame + 80], dtype=torch.uint8))
                sample += 1
        assert sample == len(dataset)

    selected_train, selected_val, _ = data.make_datasets(tmp_path, 2, 17, 1 / 3, task_indices=[9], include_future=False)
    assert set(selected_train.episode_ids) | set(selected_val.episode_ids) == {4, 5, 6}
    assert "future_images" not in selected_train[0]

    mixed_train, mixed_val, _ = data.make_datasets(tmp_path, 2, 17, 1 / 3, task_indices=[4, 15])
    assert set(mixed_train.episode_ids) | set(mixed_val.episode_ids) == {1, 2, 3, 7}

    eval_windows = data.make_world_eval_windows(tmp_path, [3, 4], horizon=1, windows_per_episode=4)
    assert [(item["episode_index"], item["frame_index"]) for item in eval_windows] == [(3, 0), (3, 3), (4, 0)]
    last_window = eval_windows[1]
    frame = starts[3] + 3
    assert last_window["images"][0, 0, 0, 0].item() == frame
    assert last_window["future_images"][0, 0, 0, 0].item() == frame + 1
    assert "actions" not in last_window
