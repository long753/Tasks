"""Flow-matching Action Expert conditioned on current and subgoal latents."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class FlowBlock(nn.Module):
    """DiT-style self-attention and MLP, each modulated by the condition."""

    def __init__(self, width: int):
        super().__init__()
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 4 * width))
        self.attn_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.mlp_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        shift_a, scale_a, shift_m, scale_m = self.modulation(condition).unsqueeze(1).chunk(4, dim=-1)
        query = self.attn_norm(x) * (1 + scale_a) + shift_a
        x = x + self.attention(query, query, query, need_weights=False)[0]
        return x + self.mlp(self.mlp_norm(x) * (1 + scale_m) + shift_m)


class ActionExpert(nn.Module):
    """Flow-matching action chunk predictor conditioned on (current, subgoal) latents."""

    frequencies: Tensor

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        latent_dim: int = 192,
        width: int = 128,
        depth: int = 3,
    ):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.position = nn.Parameter(torch.randn(1, horizon, width) * 0.02)
        self.register_buffer("frequencies", torch.exp(torch.linspace(0.0, math.log(1000), width // 2)))
        self.time_embedding = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.condition = nn.Linear(2 * latent_dim, width)
        self.input = nn.Linear(action_dim, width)
        self.blocks = nn.ModuleList(FlowBlock(width) for _ in range(depth))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, action_dim))

    def forward(self, x: Tensor, time: Tensor, current: Tensor, subgoal: Tensor) -> Tensor:
        phase = time[:, None] * self.frequencies
        time_features = torch.cat((phase.sin(), phase.cos()), dim=-1)
        condition = self.condition(torch.cat((current, subgoal), dim=-1)) + self.time_embedding(time_features)
        x = self.input(x) + self.position
        for block in self.blocks:
            x = block(x, condition)
        return self.output(x)

    def loss(self, actions: Tensor, current: Tensor, subgoal: Tensor) -> Tensor:
        target = actions.float()
        noise = torch.randn_like(target)
        time = torch.rand(target.size(0), device=target.device)
        noisy = torch.lerp(noise, target, time[:, None, None])
        velocity = self(noisy, time, current, subgoal).float()
        return F.mse_loss(velocity, target - noise)

    @torch.no_grad()
    def sample(
        self,
        current: Tensor,
        subgoal: Tensor,
        steps: int,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        x = torch.randn(
            current.size(0),
            self.horizon,
            self.action_dim,
            device=current.device,
            generator=generator,
        )
        for i in range(steps):
            time = x.new_full((x.size(0),), i / steps)
            x = x + self(x, time, current, subgoal) / steps
        return x
