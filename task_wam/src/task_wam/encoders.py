"""Visual patch features with an optional EMA target, and frozen language features."""

import math
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

if TYPE_CHECKING:
    from transformers import PreTrainedModel

GRID_SIZE = 7  # DINOv3 sees 224 px as 14×14 patches; exact 2×2 pooling keeps cells aligned.


class Representations(nn.Module):
    projection: Tensor | None
    target_vision: "PreTrainedModel | None"

    def __init__(
        self,
        vision_model: str | Path = "facebook/dinov3-vitl16-pretrain-lvd1689m",
        text_model: str | Path = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        super().__init__()
        self.processor = AutoImageProcessor.from_pretrained(vision_model, use_fast=True)
        self.vision = AutoModel.from_pretrained(vision_model)
        self.target_vision = None
        self.tokenizer = AutoTokenizer.from_pretrained(text_model)
        self.language = AutoModel.from_pretrained(text_model)

        patch_size = self.vision.config.patch_size
        self.patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else tuple(patch_size)
        hidden = self.vision.config.hidden_size
        self.image_dim = min(hidden, 256)
        self.text_dim = self.language.config.hidden_size
        projection = None
        if self.image_dim < hidden:
            generator = torch.Generator(device="cpu").manual_seed(0)
            projection = torch.randn(hidden, self.image_dim, generator=generator, device="cpu", dtype=torch.float32)
            projection.mul_(hidden**-0.5)
        self.register_buffer("projection", projection, persistent=False)
        self.requires_grad_(False)
        self.eval()

    @classmethod
    def from_checkpoint(cls, checkpoint: dict, *, with_target: bool = False) -> "Representations":
        config = dict(checkpoint["encoders"])
        if config.pop("joint_views", False):
            raise ValueError("Unsupported joint_views checkpoint")
        encoders = cls(**config)
        encoders.load_vision(checkpoint, with_target=with_target)
        return encoders

    def load_vision(self, checkpoint: dict, *, with_target: bool = False) -> None:
        if (weights := checkpoint.get("vision_online")) is not None:
            self.vision.load_state_dict(weights)
        if with_target and (weights := checkpoint.get("vision_target")) is not None:
            self.init_target().load_state_dict(weights)

    def init_target(self) -> "PreTrainedModel":
        self.target_vision = deepcopy(self.vision).requires_grad_(False).eval()
        return self.target_vision

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        if self.target_vision is not None:
            torch._foreach_lerp_(list(self.target_vision.parameters()), list(self.vision.parameters()), 1 - momentum)

    def train(self, mode: bool = True):
        # Eval mode fixes DINOv3 patch coordinates without disabling gradients.
        return super().train(False)

    def images(self, pixels: Tensor) -> Tensor:
        """Encode [B, (K,), 2, 3, H, W] as [B, (K,), 2, GRID_SIZE², D]."""
        return self.image_features(pixels)[1]

    @torch.no_grad()
    def future_images(self, pixels: Tensor) -> Tensor:
        return self.image_features(pixels, target=True)[1]

    def image_features(self, pixels: Tensor, *, target: bool = False) -> tuple[Tensor, Tensor]:
        """Return per-camera patch grids before and after projection in one pass."""
        vision = self.target_vision if target and self.target_vision is not None else self.vision
        values = self.processor(
            pixels.flatten(0, -4), input_data_format="channels_first", return_tensors="pt", device=vision.device
        )["pixel_values"]
        height = values.size(-2) // self.patch_size[0]
        width = values.size(-1) // self.patch_size[1]
        # DINO prepends CLS and register tokens; slice the actual spatial patch count.
        tokens = vision(pixel_values=values).last_hidden_state[:, -(height * width) :]
        grid = tokens.transpose(1, 2).unflatten(-1, (height, width))
        with torch.autocast(device_type=grid.device.type, enabled=False):
            pooled = F.adaptive_avg_pool2d(grid.float(), GRID_SIZE).flatten(2).transpose(1, 2)
            patches = pooled if self.projection is None else pooled @ self.projection.float()
            patches = F.normalize(patches, dim=-1).mul_(math.sqrt(self.image_dim))
        return pooled.unflatten(0, pixels.shape[:-3]), patches.unflatten(0, pixels.shape[:-3])

    @torch.no_grad()
    def text(self, tasks: list[str]) -> tuple[Tensor, Tensor]:
        """Return L2-normalized token features [B, L, D] and their validity mask [B, L]."""
        inputs = self.tokenizer(tasks, padding=True, truncation=True, max_length=64, return_tensors="pt")
        inputs = inputs.to(self.language.device)
        tokens = self.language(**inputs).last_hidden_state.float()
        return F.normalize(tokens, dim=-1), inputs["attention_mask"].bool()
