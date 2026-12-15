"""Index the strict non-benchmark pi05_raw release for the project's LeRobot v3 reader."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from task_wam.data import _task_names

SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
CAMERAS = {
    "observation.images.image": "observation.images.image",
    "observation.images.image2": "observation.images.wrist_image",
}


def _prepare(source: Path, reference: Path, output: Path):
    tasks = {text: index for index, text in _task_names(reference).items()}
    benchmark = json.loads((source / "provenance/benchmark_selection_1800.json").read_text())
    excluded = {item["item_id"] for item in benchmark["episodes"]}
    seen = set()
    counts = Counter()
    episodes = []
    start = 0
    for chunk, suite in enumerate(SUITES):
        root = source / suite
        info = json.loads((root / "meta/info.json").read_text())
        local_tasks = {
            r["task_index"]: r["task"] for r in map(json.loads, (root / "meta/tasks.jsonl").read_text().splitlines())
        }
        # 保留原视频和时间轴，每个套件的两路相机各建一个相对目录链接。
        for camera, original in CAMERAS.items():
            videos = root / "videos/chunk-000" / original
            link = output / "videos" / camera / f"chunk-{chunk:03d}"
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(os.path.relpath(videos, link.parent), target_is_directory=True)

        tables = []
        for line in (root / "meta/episodes.jsonl").read_text().splitlines():
            episode = json.loads(line)
            local = episode["episode_index"]
            path = root / info["data_path"].format(episode_chunk=0, episode_index=local)
            table = pq.read_table(path).replace_schema_metadata(None)
            n = len(table)
            (item,) = table["source.item_id"].unique().to_pylist()
            (task,) = table["task_index"].unique().to_pylist()
            text = local_tasks[task]
            counts[text] += 1
            if item in excluded or item in seen:
                raise ValueError(f"Benchmark overlap or duplicate: {item}")
            seen.add(item)
            if (
                episode["tasks"] != [text]
                or n != episode["length"]
                or not np.allclose(table["timestamp"].to_numpy(), np.arange(n) / 20)
            ):
                raise ValueError(f"Inconsistent task, frame count or timestamps: {path}")
            index = len(episodes)
            row = {
                "episode_index": index,
                "tasks": [text],
                "length": n,
                "source.item_id": item,
                "dataset_from_index": start,
                "dataset_to_index": start + n,
                "data/chunk_index": chunk,
                "data/file_index": 0,
            }
            for camera in CAMERAS:
                key = f"videos/{camera}"
                video = output / key / f"chunk-{chunk:03d}/episode_{local:06d}.mp4"
                with av.open(str(video)) as container:
                    stream = container.streams.video[0]
                    if (stream.frames, stream.average_rate, stream.width, stream.height) != (n, 20, 256, 256):
                        raise ValueError(f"Video does not match episode: {video}")
                row.update(
                    {
                        f"{key}/chunk_index": chunk,
                        f"{key}/file_index": local,
                        f"{key}/from_timestamp": 0.0,
                        f"{key}/to_timestamp": n / 20,
                    }
                )
            episodes.append(row)
            # 不变换夹爪或本体状态，只重排全局索引。
            for key, values in (
                ("index", np.arange(start, start + n)),
                ("episode_index", np.full(n, index)),
                ("task_index", np.full(n, tasks[text])),
            ):
                table = table.set_column(table.schema.get_field_index(key), key, pa.array(values))
            tables.append(table)
            start += n
        shard = output / f"data/chunk-{chunk:03d}/file-000.parquet"
        shard.parent.mkdir(parents=True)
        pq.write_table(pa.concat_tables(tables), shard)
        print(f"{suite}: {len(tables)} episodes, {sum(map(len, tables))} frames")

    if counts != Counter(dict.fromkeys(tasks, 45)) or start != 284502:
        raise ValueError("Expected 45 episodes per task and 284502 frames in the strict release")
    meta = output / "meta"
    (meta / "episodes/chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(episodes), meta / "episodes/chunk-000/file-000.parquet")
    (meta / "tasks.parquet").write_bytes((reference / "meta/tasks.parquet").read_bytes())
    features = info["features"]
    features["observation.images.image2"] = features.pop("observation.images.wrist_image")
    info.update(
        codebase_version="v3.0",
        total_tasks=len(tasks),
        total_episodes=len(episodes),
        total_frames=start,
        total_chunks=len(SUITES),
        total_videos=2 * len(episodes),
        splits={"train": f"0:{len(episodes)}"},
        data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        video_path="videos/{video_key}/chunk-{chunk_index:03d}/episode_{file_index:06d}.mp4",
    )
    (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/libero_dynamic/pi05_raw"))
    parser.add_argument("--reference", type=Path, default=Path("datasets/lerobot_libero"))
    parser.add_argument("--output", type=Path, default=Path("datasets/lerobot_libero_dynamic"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        _prepare(args.source, args.reference, Path(tmp))
        Path(tmp).rename(args.output)
    print(f"Prepared {args.output}")


if __name__ == "__main__":
    main()
