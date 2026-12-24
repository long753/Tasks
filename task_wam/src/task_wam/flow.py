"""Rectified flow matching primitives, gated temporal history, and flow transformer blocks."""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .encoders import GRID_SIZE

# Fused condition tokens [B, N, W] and their visibility mask [B, N].
Context = tuple[Tensor, Tensor]


def euler_sample(field: Callable[[Tensor, Tensor, Context], Tensor], x: Tensor, context: Context, steps: int) -> Tensor:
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


class GatedHistory(nn.Module):
    """当前帧只查询同一路历史，零门控初始化保留当前特征。"""

    def __init__(self, dim: int, tokens: int):
        super().__init__()
        self.position = nn.Parameter(torch.randn(tokens, dim) * 0.02)
        self.time = nn.Linear(1, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, frames: Tensor, times: Tensor, valid: Tensor) -> Tensor:
        current = frames[:, -1]
        position = self.position.to(frames.dtype)
        query = self.norm(current + position)
        history = frames[:, :-1] + position + self.time(times[:, :-1, None]).unsqueeze(2)
        memory = self.norm(history).flatten(1, 2)
        padding = (~valid[:, :-1]).repeat_interleave(current.size(1), dim=1)
        # 首帧没有历史：避免全遮蔽的 softmax，并严格跳过残差。
        empty = padding.all(dim=1)
        padding[:, 0] &= ~empty
        delta = self.attention(query, memory, memory, key_padding_mask=padding, need_weights=False)[0]
        return current + self.gate.tanh() * delta.masked_fill(empty[:, None, None], 0)


class ModalityHistory(nn.Module):
    def __init__(self, vision_dim: int, width: int):
        super().__init__()
        self.main = GatedHistory(vision_dim, GRID_SIZE**2)
        self.wrist = GatedHistory(vision_dim, GRID_SIZE**2)
        self.state = GatedHistory(width, 1)

    def forward(self, images: Tensor, proprio: Tensor, times: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        main = self.main(images[:, :, 0], times, valid)
        wrist = self.wrist(images[:, :, 1], times, valid)
        state = self.state(proprio.unsqueeze(2), times, valid)
        return torch.stack((main, wrist), dim=1), state.squeeze(1)


class FlowBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        self.self_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.self_qkv = nn.Linear(width, 3 * width)
        self.self_out = nn.Linear(width, width)
        self.cross_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.cross_q = nn.Linear(width, width)
        self.cross_kv = nn.Linear(width, 2 * width)
        self.cross_out = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: Tensor, time: Tensor, context: Context, allowed: Tensor) -> Tensor:
        memory, visible = context
        shift_s, scale_s, shift_c, scale_c, shift_m, scale_m = self.modulation(time).unsqueeze(1).chunk(6, dim=-1)
        z = self.self_norm(x) * (1 + scale_s) + shift_s
        q, k, v = self.self_qkv(z).unflatten(-1, (3, 4, -1)).permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = x + self.self_out(z.transpose(1, 2).flatten(2))

        q = self.cross_q(self.cross_norm(x) * (1 + scale_c) + shift_c).unflatten(-1, (4, -1)).transpose(1, 2)
        k, v = self.cross_kv(memory).unflatten(-1, (2, 4, -1)).permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=visible[:, None, None, :])
        x = x + self.cross_out(z.transpose(1, 2).flatten(2))
        return x + self.mlp(self.mlp_norm(x) * (1 + scale_m) + shift_m)
