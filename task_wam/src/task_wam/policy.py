"""Checkpoint inference with the same raw state and action statistics as training."""

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor

from task_wam.model import WAM
from task_wam.representation import Representations


def normalize_state(state: Tensor, stats: Mapping[str, Tensor]) -> Tensor:
    return (state - stats["state_mean"]) / stats["state_std"]


def normalize_actions(actions: Tensor, stats: Mapping[str, Tensor]) -> Tensor:
    return (actions - stats["action_mean"]) / stats["action_std"]


def denormalize_actions(actions: Tensor, stats: Mapping[str, Tensor]) -> Tensor:
    return torch.addcmul(stats["action_mean"], actions, stats["action_std"])


class WAMPolicy:
    def __init__(self, model: WAM, encoders: Representations, stats: Mapping[str, Tensor], device: torch.device):
        self.model = model.to(device).eval()
        self.encoders = encoders.to(device).eval()
        self.stats = {name: value.to(device) for name, value in stats.items()}
        self.device = device

    @classmethod
    def from_checkpoint(cls, path: Path, device: torch.device) -> "WAMPolicy":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = WAM(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model"])
        return cls(model, Representations(**checkpoint["encoders"]), checkpoint["stats"], device)

    @torch.inference_mode()
    def encode_task(self, task: str) -> Tensor:
        return self.encoders.text([task])

    @torch.inference_mode()
    def plan(self, images: Tensor, state: Tensor, text: Tensor, *, steps: int, count: int) -> Tensor:
        features = self.encoders.images(images.to(self.device))
        state = normalize_state(state.to(self.device), self.stats)
        actions = self.model.plan(features, state, text, steps=steps)
        return denormalize_actions(actions[0, :count], self.stats).cpu()
