"""Masked flow transformer for action generation and dual-horizon visual supervision."""

import math

import torch
from torch import Tensor, nn

from .encoders import GRID_SIZE, Representations
from .flow import Context, FlowBlock, ModalityHistory, euler_sample

_PATCHES = GRID_SIZE**2
_OBSERVATION = 2 * _PATCHES + 1  # Dual-view patches plus one proprio token; text tokens follow.


def future_targets(encoders: Representations, pixels: Tensor) -> Tensor:
    """Encode the t+main_horizon main view and t+wrist_horizon wrist view."""
    return encoders.future_images(torch.stack((pixels[:, 0, 0], pixels[:, 1, 1]), dim=1))


class GenerationExpert(nn.Module):
    allowed: Tensor
    frequencies: Tensor

    def __init__(
        self,
        text_dim: int,
        vision_dim: int | None = None,
        width: int = 384,
        depth: int = 8,
        horizon: int = 8,
        main_horizon: int = 12,
        wrist_horizon: int = 4,
        history_length: int = 5,
        history_stride: int = 2,
        fusion_depth: int = 2,
    ):
        super().__init__()
        if width < 4 or width % 4:
            raise ValueError("GenerationExpert width must be a positive multiple of four")
        vision_dim = width if vision_dim is None else vision_dim
        self.vision_dim = vision_dim
        self.horizon = horizon
        self.future_horizons = (main_horizon, wrist_horizon)
        self.history_length = history_length
        self.history_stride = history_stride
        self.proprio = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width))
        self.temporal = ModalityHistory(vision_dim, width) if history_length > 1 else None
        self.image_input = nn.Linear(vision_dim, width)
        self.text_input = nn.Linear(text_dim, width)
        self.context_position = nn.Parameter(torch.randn(_OBSERVATION, width) * 0.02)
        self.fusion = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, 4, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(fusion_depth)
        )
        for block in self.fusion:
            for layer in (block.self_attn.out_proj, block.linear2):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.norm = nn.LayerNorm(width)
        self.action_input = nn.Linear(7, width)
        self.future_input = nn.Linear(vision_dim, width)
        self.position = nn.Parameter(torch.randn(horizon + 2 * _PATCHES, width) * 0.02)
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, math.log(1000), width // 2)), persistent=False)
        self.time_embedding = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(FlowBlock(width) for _ in range(depth))
        self.action_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))
        self.main_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vision_dim))
        self.wrist_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vision_dim))

        # SDPA 的 True 表示可见：干净 context 通过独立交叉注意力读取，动作分支不看未来视觉。
        roles = torch.tensor([0] * horizon + [1] * (2 * _PATCHES))
        self.register_buffer("allowed", roles[:, None] >= roles[None, :], persistent=False)

    def observe(
        self, images: Tensor, state: Tensor, times: Tensor | None = None, valid: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        proprio = self.proprio(state)
        if self.temporal is None:
            return images, proprio
        if times is None or valid is None:
            raise ValueError("Temporal observation requires relative timestamps and a validity mask")
        return self.temporal(images, proprio, times, valid)

    def condition(
        self, images: Tensor, proprio: Tensor, text: Tensor, text_valid: Tensor, proprio_valid: Tensor | None = None
    ) -> Context:
        """Fuse dual-view patches, proprio and instruction tokens; masked tokens are hidden from every query."""
        observation = torch.cat((self.image_input(images.flatten(1, 2)), proprio[:, None]), dim=1)
        x = torch.cat((observation + self.context_position, self.text_input(text)), dim=1)
        visible = text_valid.new_ones(len(x), _OBSERVATION)
        if proprio_valid is not None:
            visible[:, -1] = proprio_valid
        visible = torch.cat((visible, text_valid), dim=1)
        for layer in self.fusion:
            x = layer(x, src_key_padding_mask=~visible)
        return self.norm(x), visible

    def _generate(
        self, actions: Tensor, time: Tensor, context: Context, future: Tensor | None = None, valid: Tensor | None = None
    ) -> Tensor:
        x = self.action_input(actions)
        if future is not None:
            x = torch.cat((x, self.future_input(future.flatten(1, 2))), dim=1)
        x = x + self.position[: x.size(1)]
        allowed = self.allowed[: x.size(1), : x.size(1)]
        if valid is not None:
            allowed = allowed & valid[:, None, None, :]
        phase = time[:, None] * self.frequencies
        embedding = self.time_embedding(torch.cat((phase.sin(), phase.cos()), dim=-1))
        for block in self.blocks:
            x = block(x, embedding, context, allowed)
        return x

    def forward(self, actions: Tensor, time: Tensor, context: Context) -> Tensor:
        return self.action_head(self._generate(actions, time, context))

    def loss_sums(
        self, context: Context, actions: Tensor, future: Tensor, action_valid: Tensor, future_valid: Tensor
    ) -> tuple[Tensor, Tensor]:
        # 同一生成时间，三个模态分别采样独立噪声。返回有效 token 的和与计数，便于跨卡归一化。
        actions, future = actions.float(), future.detach().float()
        time = torch.rand(actions.size(0), device=actions.device)
        a_noise, v_noise = torch.randn_like(actions), torch.randn_like(future)
        valid = torch.cat((action_valid, future_valid.repeat_interleave(_PATCHES, dim=1)), dim=1)
        x = self._generate(
            torch.lerp(a_noise, actions, time[:, None, None]),
            time,
            context,
            torch.lerp(v_noise, future, time[:, None, None, None]),
            valid,
        )
        a, main, wrist = x.split((self.horizon, _PATCHES, _PATCHES), dim=1)
        a_error = (self.action_head(a).float() - (actions - a_noise)).square().mean(-1)
        visual = torch.stack((self.main_head(main), self.wrist_head(wrist)), dim=1)
        v_error = (visual.float() - (future - v_noise)).square().mean((-2, -1))
        a_sum = a_error.masked_fill(~action_valid, 0).sum()
        sums = torch.cat((a_sum.view(1), v_error.masked_fill(~future_valid, 0).sum(0)))
        counts = torch.cat((action_valid.sum().view(1), future_valid.sum(0)))
        return sums, counts

    @torch.no_grad()
    def sample_actions(self, context: Context, steps: int, generator: torch.Generator | None = None) -> Tensor:
        features = context[0]
        noise = torch.randn(features.size(0), self.horizon, 7, device=features.device, generator=generator)
        return euler_sample(self, noise, context, steps)
