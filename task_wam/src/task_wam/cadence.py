"""Convert between 10 Hz policy deltas and LIBERO's 20 Hz OSC_POSE commands."""

import torch
from torch import Tensor

CONTROL_HZ = 20
_ROTATION_SCALE = 0.5  # radians per unit of controller input


def controls_per_action(action_hz: int | None) -> int:
    if action_hz is None or action_hz == CONTROL_HZ:
        return 1
    if action_hz == 10:
        return 2
    raise ValueError("LIBERO policies support 10 or 20 Hz actions")


def _compose_rotations(first: Tensor, second: Tensor) -> Tensor:
    # OSC applies world-frame increments by left multiplication: q2 * q1.
    def quaternion(command: Tensor) -> tuple[Tensor, Tensor]:
        half = command * (_ROTATION_SCALE / 2)
        angle = torch.linalg.vector_norm(half, dim=-1, keepdim=True)
        return angle.cos(), half * torch.sinc(angle / torch.pi)

    w1, v1 = quaternion(first)
    w2, v2 = quaternion(second)
    w = w2 * w1 - (v2 * v1).sum(-1, keepdim=True)
    v = w2 * v1 + w1 * v2 + torch.linalg.cross(v2, v1)
    half_angle = torch.atan2(torch.linalg.vector_norm(v, dim=-1, keepdim=True), w)
    return v * (2 / _ROTATION_SCALE) / torch.sinc(half_angle / torch.pi)


def merge_actions(actions: Tensor) -> Tensor:
    """Pack pairs before normalization. Keep an unpaired final row aligned with its observation."""
    merged = actions[::2].clone()
    second = actions[1::2]
    pairs = merged[: len(second)]
    pairs[:, :3] += second[:, :3]
    pairs[:, 3:6] = _compose_rotations(pairs[:, 3:6], second[:, 3:6])
    pairs[:, 6] = second[:, 6]
    return merged


def expand_actions(actions: Tensor) -> Tensor:
    """Split each pose increment equally; hold the gripper command for both control ticks."""
    commands = actions.repeat_interleave(2, dim=-2)
    commands[..., :6] *= 0.5
    return commands
