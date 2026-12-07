"""Frozen visual patch and task-language representations."""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

GRID_SIZE = 4


class Representations(nn.Module):
    projection: Tensor | None

    def __init__(
        self,
        vision_model: str | Path = "facebook/dinov3-vitl16-pretrain-lvd1689m",
        text_model: str | Path = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        super().__init__()
        self.processor = AutoImageProcessor.from_pretrained(vision_model, use_fast=True)
        self.vision = AutoModel.from_pretrained(vision_model)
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

    def train(self, mode: bool = True):
        # In particular, DINOv3 perturbs its patch coordinates in training mode.
        return super().train(False)

    @torch.no_grad()
    def images(self, pixels: Tensor) -> Tensor:
        """Encode uint8 RGB [B, 2, 3, H, W] as [B, 2, 16, D]."""
        values = self.processor(
            pixels.flatten(0, 1), input_data_format="channels_first", return_tensors="pt", device=self.vision.device
        )["pixel_values"]
        height = values.size(-2) // self.patch_size[0]
        width = values.size(-1) // self.patch_size[1]
        tokens = self.vision(pixel_values=values).last_hidden_state
        # Both DINO families prepend CLS and any registers; use the actual patch count.
        grid = tokens[:, -(height * width) :].transpose(1, 2).unflatten(-1, (height, width))
        with torch.autocast(device_type=grid.device.type, enabled=False):
            patches = F.adaptive_avg_pool2d(grid.float(), GRID_SIZE).flatten(2).transpose(1, 2)
            if self.projection is not None:
                patches = patches @ self.projection.float()
            patches = F.normalize(patches, dim=-1).mul_(math.sqrt(self.image_dim))
        return patches.unflatten(0, pixels.shape[:2])

    @torch.no_grad()
    def text(self, tasks: list[str]) -> Tensor:
        inputs = self.tokenizer(tasks, padding=True, truncation=True, max_length=256, return_tensors="pt")
        inputs = inputs.to(self.language.device)
        tokens = self.language(**inputs).last_hidden_state.float()
        mask = inputs["attention_mask"].unsqueeze(-1)
        mean = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return F.normalize(mean, dim=-1)
