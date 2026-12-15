"""Task-conditioned latent world and action flows for LIBERO."""

import torch
from torch import Tensor, nn

from .flow import ConditionalFlow
from .representation import GRID_SIZE

_IMAGE_SHAPE = (2, GRID_SIZE**2)


class _TemporalEncoder(nn.Module):
    """当前帧查询历史帧和自身；两个残差投影初始为零，保留单帧策略。"""

    def __init__(self, vision_dim: int, width: int):
        super().__init__()
        self.image_input = nn.Linear(vision_dim, width)
        self.position = nn.Parameter(torch.randn(2 * GRID_SIZE**2 + 1, width) * 0.02)
        self.time = nn.Linear(1, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.image_out = nn.Linear(width, vision_dim, bias=False)
        self.state_out = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.image_out.weight)
        nn.init.zeros_(self.state_out.weight)

    def forward(self, images: Tensor, proprio: Tensor, times: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        visual = self.image_input(images.flatten(2, 3))
        # 每个视角的每个格点以及本体各有独立位置；时间是相对当前帧的秒数。
        tokens = torch.cat((visual, proprio.unsqueeze(2)), dim=2)
        tokens = tokens + self.position.to(tokens.dtype) + self.time(times.unsqueeze(-1)).unsqueeze(2)
        memory = self.norm(tokens).flatten(1, 2)
        n = tokens.size(2)
        padding = (~valid).repeat_interleave(n, dim=1)
        delta = self.attention(memory[:, -n:], memory, memory, key_padding_mask=padding, need_weights=False)[0]
        current = tokens[:, -1] + delta
        current = current + self.mlp(current)
        visual_delta = self.image_out(current[:, :-1]).unflatten(1, _IMAGE_SHAPE)
        return images[:, -1] + visual_delta, proprio[:, -1] + self.state_out(current[:, -1])


class _VisualFlow(ConditionalFlow):
    def __init__(
        self,
        tokens: int,
        channels: int,
        vision_dim: int,
        text_dim: int,
        width: int,
        depth: int,
        *,
        uses_subgoal: bool = False,
        fuse_context: bool = False,
    ):
        super().__init__(tokens, channels, width, depth)
        self.image_input = nn.Linear(vision_dim, width)
        self.text_input = nn.Linear(text_dim, width)
        self.image_position = nn.Parameter(torch.randn(*_IMAGE_SHAPE, width) * 0.02)
        self.image_role = nn.Parameter(torch.randn(2, width) * 0.02) if uses_subgoal else None
        self.state_text_position = nn.Parameter(torch.randn(2, width) * 0.02)
        self.context_norm = nn.LayerNorm(width)
        self.context_fusion = None
        if fuse_context:
            block = nn.TransformerEncoderLayer(
                width, 4, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            )
            # Start as the identity without cutting the first gradients to the two residual outputs.
            for output in (block.self_attn.out_proj, block.linear2):
                nn.init.zeros_(output.weight)
                assert output.bias is not None
                nn.init.zeros_(output.bias)
            self.context_fusion = block

    def _image_tokens(self, images: Tensor, role: int) -> Tensor:
        tokens = self.image_input(images)
        tokens = tokens + self.image_position.to(tokens.dtype)
        if self.image_role is not None:
            tokens = tokens + self.image_role[role].to(tokens.dtype)
        return tokens.flatten(1, 2)

    def condition(self, images: Tensor, proprio: Tensor, text: Tensor, subgoal: Tensor | None = None) -> Tensor:
        text = self.text_input(text)
        state_text = torch.stack((proprio, text), dim=1) + self.state_text_position.to(text.dtype)
        tokens = [self._image_tokens(images, 0), state_text]
        if subgoal is not None:
            tokens.append(self._image_tokens(subgoal, 1))
        context = torch.cat(tokens, dim=1)
        if self.context_fusion is not None:
            context = self.context_fusion(context)
        return self.context_norm(context)


class WAM(nn.Module):
    def __init__(
        self,
        mode: str,
        vision_dim: int,
        text_dim: int,
        horizon: int,
        width: int,
        world_depth: int,
        action_depth: int,
        world_context_fusion: bool = False,
        history_length: int = 1,
        history_stride: int = 2,
    ):
        super().__init__()
        if mode not in ("wam", "action_only"):
            raise ValueError(f"Unknown model mode: {mode!r}")
        self.proprio = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width))
        self.world = (
            _VisualFlow(
                _IMAGE_SHAPE[0] * _IMAGE_SHAPE[1],
                vision_dim,
                vision_dim,
                text_dim,
                width,
                world_depth,
                fuse_context=world_context_fusion,
            )
            if mode == "wam"
            else None
        )
        self.action = _VisualFlow(horizon, 7, vision_dim, text_dim, width, action_depth, uses_subgoal=mode == "wam")
        self.history_length = history_length
        self.history_stride = history_stride
        self.temporal = _TemporalEncoder(vision_dim, width) if history_length > 1 else None

    def observe(
        self, images: Tensor, state: Tensor, times: Tensor | None = None, valid: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        proprio = self.proprio(state)
        if self.temporal is None:
            return images, proprio
        if times is None or valid is None:
            raise ValueError("Temporal observation requires relative timestamps and a validity mask")
        return self.temporal(images, proprio, times, valid)

    def loss(
        self,
        images: Tensor,
        state: Tensor,
        text: Tensor,
        actions: Tensor,
        future: Tensor | None = None,
        times: Tensor | None = None,
        valid: Tensor | None = None,
    ) -> dict[str, Tensor]:
        images, proprio = self.observe(images, state, times, valid)
        losses = {}
        if self.world is not None:
            if future is None:
                raise ValueError("WAM training requires ground-truth future images")
            future = future.detach()
            losses["world"] = self.world.loss(future.flatten(1, 2), self.world.condition(images, proprio, text))
        else:
            future = None
        losses["action"] = self.action.loss(actions, self.action.condition(images, proprio, text, future))
        return losses

    @torch.no_grad()
    def sample_future(self, images: Tensor, proprio: Tensor, text: Tensor, steps: int = 8) -> Tensor:
        if self.world is None:
            raise ValueError("Action-only mode has no world model")
        future = self.world.sample(self.world.condition(images, proprio, text), steps)
        return future.unflatten(1, _IMAGE_SHAPE)

    @torch.no_grad()
    def sample_actions(
        self, images: Tensor, proprio: Tensor, text: Tensor, subgoal: Tensor | None = None, steps: int = 8
    ) -> Tensor:
        if self.world is not None and subgoal is None:
            raise ValueError("WAM action sampling requires a subgoal; call sample_future first")
        if self.world is None and subgoal is not None:
            raise ValueError("Action-only mode does not use a subgoal")
        return self.action.sample(self.action.condition(images, proprio, text, subgoal), steps)
