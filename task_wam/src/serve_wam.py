"""Serve one WAM checkpoint to LIBERO-Dynamic over the OpenPI websocket protocol."""

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import msgpack
import numpy as np
import torch
from websockets.sync.server import serve

from task_wam.cadence import CONTROL_HZ, controls_per_action
from task_wam.policy import ObservationHistory, WAMPolicy, control_actions


def _unpack(value):
    if b"__ndarray__" not in value:
        return value
    return np.frombuffer(value[b"data"], dtype=value[b"dtype"]).reshape(value[b"shape"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--replan-steps", type=int, help="20 Hz commands per request (default: history stride or one model action)"
    )
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--latency-seconds", type=float, default=0.0, help="Fixed sync_hold delay per replan")
    timing.add_argument("--timing-file", type=Path, help="Per-connection timing supplied by eval_dynamic.py")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    if not math.isfinite(args.latency_seconds) or args.latency_seconds < 0:
        parser.error("--latency-seconds must be finite and nonnegative")
    policy = WAMPolicy.from_checkpoint(args.checkpoint, torch.device(args.device))
    model = policy.model
    if args.replan_steps is None:
        args.replan_steps = model.history_stride if model.history_length > 1 else controls_per_action(model.action_hz)
    try:
        policy.history_interval(args.replan_steps)
    except ValueError as exc:
        parser.error(str(exc))
    encode_task = lru_cache(maxsize=40)(policy.encode_task)
    metadata = msgpack.packb({"model": "WAM", "horizon": policy.control_horizon, "steps": args.steps})

    @torch.inference_mode()
    def handle(ws):
        # Formal evaluation opens one connection per episode. Calibration reuses one
        # connection, taking a single control step without a hold between requests.
        settings = json.loads(args.timing_file.read_text()) if args.timing_file else {}
        samples = settings.get("samples_per_item")
        replan = 1 if samples else args.replan_steps
        # sync_hold applies the packet's six-decimal sim_latency_s before the first action.
        interval = replan / CONTROL_HZ + round(settings.get("latency_seconds", args.latency_seconds), 6)
        history = ObservationHistory(policy, replan)
        torch.manual_seed(args.seed)
        ws.send(metadata)
        for index, message in enumerate(ws):
            request = index % samples if samples else index
            if index and request == 0:
                history = ObservationHistory(policy, replan)
            obs = msgpack.unpackb(message, object_hook=_unpack)
            # OpenPI 客户端已经旋转双相机图像，并把四元数转成了轴角。
            views = np.stack((obs["observation/image"], obs["observation/wrist_image"]))
            pixels = torch.from_numpy(views).permute(0, 3, 1, 2).unsqueeze(0)
            state = torch.tensor(obs["observation/state"], dtype=torch.float32, device=policy.device)[None]
            _, current, proprio = history.observe(pixels, state, request * interval)
            text = encode_task(obs["prompt"])
            world_context = goal = None
            if model.world is not None:
                world_context = model.world.condition(current, proprio, text)
                goal = model.sample_future(world_context, args.steps)
            context = model.action_context(current, proprio, text, goal, world_context)
            chunk = model.action.sample(context, args.steps)
            actions = control_actions(chunk[0], policy.stats, model.action_hz).clamp_(-1, 1)
            ws.send(msgpack.packb({"actions": actions.tolist()}))

    with serve(handle, "127.0.0.1", args.port, compression=None) as server:
        print(server.socket.getsockname()[1], policy.control_horizon, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
