"""Checkpoint inference with the same raw state and action statistics as training."""

from collections import deque
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor

from task_wam.cadence import controls_per_action, expand_actions
from task_wam.model import WAM
from task_wam.representation import Representations


def normalize_state(state: Tensor, stats: Mapping[str, Tensor]) -> Tensor:
    return (state - stats["state_mean"]) / stats["state_std"]


def normalize_actions(actions: Tensor, stats: Mapping[str, Tensor]) -> Tensor:
    return (actions - stats["action_mean"]) / stats["action_std"]


def denormalize_actions(actions: Tensor, stats: Mapping[str, Tensor]) -> Tensor:
    return torch.addcmul(stats["action_mean"], actions, stats["action_std"])


def control_actions(
    chunk: Tensor, stats: Mapping[str, Tensor], action_hz: int | None, count: int | None = None
) -> Tensor:
    """Decode a prefix in 20 Hz commands, splitting motion before the caller clips it."""
    ticks = controls_per_action(action_hz)
    if count is not None:
        chunk = chunk[..., : (count + ticks - 1) // ticks, :]
    actions = denormalize_actions(chunk, stats)
    if ticks == 1:
        return actions
    actions = expand_actions(actions)
    return actions[..., :count, :] if count is not None and count % ticks else actions


class WAMPolicy:
    def __init__(self, model: WAM, encoders: Representations, stats: Mapping[str, Tensor], device: torch.device):
        self.model = model.to(device).eval()
        self.encoders = encoders.to(device).eval()
        self.stats = {name: value.to(device) for name, value in stats.items()}
        self.device = device
        self.control_horizon = model.action.tokens * controls_per_action(model.action_hz)

    @classmethod
    def from_checkpoint(cls, path: Path, device: torch.device, *, with_target: bool = False) -> "WAMPolicy":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = WAM(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model"])
        encoders = Representations.from_checkpoint(checkpoint, with_target=with_target)
        return cls(model, encoders, checkpoint["stats"], device)

    @torch.inference_mode()
    def encode_task(self, task: str) -> Tensor:
        return self.encoders.text([task])

    def history_interval(self, replan_steps: int) -> int:
        """Number of policy requests between consecutive history frames."""
        if not 1 <= replan_steps <= self.control_horizon:
            raise ValueError(f"--replan-steps must be between 1 and checkpoint horizon {self.control_horizon}")
        if self.model.history_length == 1:
            return 1
        stride = self.model.history_stride
        if stride % replan_steps:
            raise ValueError(f"--replan-steps ({replan_steps}) must divide checkpoint history_stride ({stride})")
        return stride // replan_steps


class ObservationHistory:
    """One episode's cached dual-view features, normalized states and simulation times."""

    def __init__(self, policy: WAMPolicy, replan_steps: int):
        self.policy = policy
        self.interval = policy.history_interval(replan_steps)
        self.length = policy.model.history_length
        self.frames: deque[tuple[Tensor, Tensor, float]] = deque(maxlen=1 + (self.length - 1) * self.interval)

    def observe(self, pixels: Tensor, state: Tensor, seconds: float) -> tuple[Tensor, Tensor, Tensor]:
        """Return raw current features for the copy baseline and shared world/action conditions."""
        policy = self.policy
        raw = policy.encoders.images(pixels.to(policy.device))
        state = normalize_state(state.to(policy.device), policy.stats)
        if self.length == 1:
            return raw, *policy.model.observe(raw, state)

        self.frames.append((raw, state, seconds))
        end = len(self.frames)
        indices = range(end - 1 - (self.length - 1) * self.interval, end, self.interval)
        window = [self.frames[max(0, i)] for i in indices]
        images = torch.stack([frame[0] for frame in window], dim=1)
        states = torch.stack([frame[1] for frame in window], dim=1)
        times = torch.tensor([[t - seconds for _, _, t in window]], dtype=torch.float32)
        valid = torch.tensor([[i >= 0 for i in indices]])
        current, proprio = policy.model.observe(
            images, states, times.to(policy.device, non_blocking=True), valid.to(policy.device, non_blocking=True)
        )
        return raw, current, proprio
