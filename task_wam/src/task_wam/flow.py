"""Conditional diffusion transformer and rectified flow matching."""

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _euler(field: Callable[[Tensor, Tensor, Tensor], Tensor], x: Tensor, context: Tensor, steps: int) -> Tensor:
    if steps < 1:
        raise ValueError("Euler steps must be positive")
    dt = 1 / steps
    for i in range(steps):
        time = x.new_full((x.size(0),), i * dt)
        x = torch.add(x, field(x, time, context), alpha=dt)
    return x


def masked_mse(prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """每个窗口只对真实动作求均值，短窗口与完整窗口权重相同。"""
    error = (prediction.float() - target).square().mean(dim=-1)
    return (error.masked_fill(~valid, 0).sum(dim=1) / valid.sum(dim=1)).mean()


class _DiTBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        self.self_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.cross_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.mlp_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: Tensor, time: Tensor, context: Tensor, padding: Tensor | None = None) -> Tensor:
        shift_s, scale_s, shift_c, scale_c, shift_m, scale_m = self.modulation(time).unsqueeze(1).chunk(6, dim=-1)
        q = self.self_norm(x) * (1 + scale_s) + shift_s
        x = x + self.self_attn(q, q, q, key_padding_mask=padding, need_weights=False)[0]
        q = self.cross_norm(x) * (1 + scale_c) + shift_c
        x = x + self.cross_attn(q, context, context, need_weights=False)[0]
        return x + self.mlp(self.mlp_norm(x) * (1 + scale_m) + shift_m)


class ConditionalFlow(nn.Module):
    frequencies: Tensor

    def __init__(self, tokens: int, channels: int, width: int, depth: int):
        super().__init__()
        if width < 4 or width % 4:
            raise ValueError("Flow width must be a positive multiple of four")
        if depth < 1:
            raise ValueError("Flow depth must be positive")
        self.tokens = tokens
        self.channels = channels
        self.position = nn.Parameter(torch.randn(tokens, width) * 0.02)
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, math.log(1000), width // 2)), persistent=False)
        self.time_embedding = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.input = nn.Linear(channels, width)
        self.blocks = nn.ModuleList(_DiTBlock(width) for _ in range(depth))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels))

    def forward(self, x: Tensor, time: Tensor, context: Tensor, padding: Tensor | None = None) -> Tensor:
        phase = time[:, None] * self.frequencies
        time_embedding = self.time_embedding(torch.cat((phase.sin(), phase.cos()), dim=-1))
        x = self.input(x)
        x = x + self.position.to(x.dtype)
        for block in self.blocks:
            x = block(x, time_embedding, context, padding)
        return self.output(x)

    def loss(self, target: Tensor, context: Tensor, valid: Tensor | None = None) -> Tensor:
        target = target.float()
        noise = torch.randn_like(target)
        time = torch.rand(target.size(0), device=target.device, dtype=target.dtype)
        x = torch.lerp(noise, target, time[:, None, None])
        if valid is None:
            return F.mse_loss(self(x, time, context).float(), target - noise)
        return masked_mse(self(x, time, context, ~valid), target - noise, valid)

    def sample(self, context: Tensor, steps: int) -> Tensor:
        noise = torch.randn(context.size(0), self.tokens, self.channels, device=context.device, dtype=torch.float32)
        return _euler(self, noise, context, steps)
