"""Checkpoint inference and multi-frame observation history for 20 Hz LIBERO control."""

from collections import deque
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor

from .data import CONTROL_HZ, normalize_state
from .encoders import Representations
from .model import GenerationExpert


def load_model(checkpoint: dict) -> GenerationExpert:
    config = dict(checkpoint["model_config"])
    if config.pop("action_hz", CONTROL_HZ) != CONTROL_HZ or "main_horizon" not in config:
        raise ValueError("Unsupported legacy model checkpoint")
    model = GenerationExpert(**config)
    model.load_state_dict(checkpoint["model"])
    return model


class WAMPolicy:
    def __init__(
        self,
        model: GenerationExpert,
        encoders: Representations,
        stats: Mapping[str, Tensor],
        device: torch.device,
    ):
        self.model = model.to(device).eval()
        self.encoders = encoders.to(device).eval()
        self.stats = {name: value.to(device) for name, value in stats.items()}
        self.device = device
        self.control_horizon = model.horizon

    @classmethod
    def from_checkpoint(cls, path: Path, device: torch.device, *, with_target: bool = False) -> "WAMPolicy":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        model = load_model(checkpoint)
        encoders = Representations.from_checkpoint(checkpoint, with_target=with_target)
        return cls(model, encoders, checkpoint["stats"], device)

    @torch.inference_mode()
    def encode_task(self, task: str) -> tuple[Tensor, Tensor]:
        return self.encoders.text([task])

    @torch.inference_mode()
    def sample_actions(
        self,
        current: Tensor,
        proprio: Tensor,
        text: tuple[Tensor, Tensor],
        steps: int,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        context = self.model.condition(current, proprio, *text)
        return self.model.sample_actions(context, steps, generator)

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

    def observe(self, pixels: Tensor, state: Tensor, seconds: float) -> tuple[Tensor, Tensor]:
        policy = self.policy
        raw = policy.encoders.images(pixels.to(policy.device))
        state = normalize_state(state.to(policy.device), policy.stats)
        if self.length == 1:
            return policy.model.observe(raw, state)

        self.frames.append((raw, state, seconds))
        end = len(self.frames)
        indices = range(end - 1 - (self.length - 1) * self.interval, end, self.interval)
        window = [self.frames[max(0, i)] for i in indices]
        images = torch.stack([frame[0] for frame in window], dim=1)
        states = torch.stack([frame[1] for frame in window], dim=1)
        times = torch.tensor([[t - seconds for _, _, t in window]], dtype=torch.float32)
        valid = torch.tensor([[i >= 0 for i in indices]])
        return policy.model.observe(
            images, states, times.to(policy.device, non_blocking=True), valid.to(policy.device, non_blocking=True)
        )
