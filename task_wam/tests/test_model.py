import torch

from task_wam.cadence import expand_actions, merge_actions
from task_wam.flow import _euler, masked_mse
from task_wam.model import WAM


def test_action_loss_uses_ground_truth_without_backpropagating_to_world():
    with torch.random.fork_rng(devices=[]):
        rng = torch.random.default_generator
        rng.manual_seed(17)
        model = WAM(mode="wam", vision_dim=8, text_dim=6, horizon=3, width=16, world_depth=1, action_depth=1)
        images = torch.randn(2, 2, 16, 8)
        future = torch.randn_like(images, requires_grad=True)
        state = torch.randn(2, 8)
        text = torch.randn(2, 6)
        actions = torch.randn(2, 3, 7)
        rng.manual_seed(42)
        action_loss = model.loss(images, state, text, actions, future=future)["action"]
        rng.manual_seed(42)
        different_future_loss = model.loss(images, state, text, actions, future=-future)["action"]

    assert not torch.isclose(action_loss, different_future_loss)
    action_loss.backward()
    assert future.grad is None
    assert model.world is not None
    assert all(parameter.grad is None for parameter in model.world.parameters())
    assert torch.count_nonzero(model.proprio[0].weight.grad) > 0


def test_padded_actions_do_not_change_valid_predictions_or_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model = WAM("wam", 8, 6, 3, 16, 1, 2)
        images = torch.randn(2, 2, 16, 8)
        state, text = torch.randn(2, 8), torch.randn(2, 6)
        actions = torch.randn(2, 3, 7, requires_grad=True)
        valid = torch.tensor([[True, False, False], [True, True, True]])
        future = torch.randn_like(images)
        torch.random.default_generator.manual_seed(42)
        loss = model.loss(images, state, text, actions, future, action_valid=valid)["action"]
        torch.random.default_generator.manual_seed(42)
        changed = actions.detach().masked_fill(~valid.unsqueeze(-1), 100)
        other = model.loss(images, state, text, changed, future, action_valid=valid)["action"]
        torch.testing.assert_close(loss, other)
        (grad,) = torch.autograd.grad(loss, actions)
        assert grad[~valid].count_nonzero() == 0
        assert grad[0, 0].abs().sum() > 0
        pred = torch.tensor([[[1.0], [100.0], [100.0]], [[3.0], [3.0], [3.0]]])
        assert masked_mse(pred, torch.zeros_like(pred), valid).item() == 5.0


def test_euler_uses_left_times_and_latest_state():
    start = torch.tensor([[[1.0, -2.0]], [[0.5, 3.0]]])
    rates = torch.tensor([[[1.0]], [[-1.0]]])

    def field(x, time, context):
        return x * (1 + time[:, None, None]) * context

    # Each step multiplies the state by 1 ± dt * (1 + t), at t = 0, 1/4, 1/2, 3/4.
    factors = torch.tensor([1.25 * 1.3125 * 1.375 * 1.4375, 0.75 * 0.6875 * 0.625 * 0.5625])
    torch.testing.assert_close(_euler(field, start, rates, steps=4), start * factors[:, None, None])


def test_world_context_fusion_preserves_predictions_at_init_and_can_learn():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        baseline = WAM("wam", 8, 6, 3, 16, 1, 1)
        fused = WAM("wam", 8, 6, 3, 16, 1, 1, world_context_fusion=True)
        fused.load_state_dict(fused.state_dict() | baseline.state_dict())
        images = torch.randn(2, 2, 16, 8)
        state = torch.randn(2, 8)
        text = torch.randn(2, 6)
        noise = torch.randn(2, 32, 8)
        future = torch.randn_like(images)
        actions = torch.randn(2, 3, 7)

        assert baseline.world is not None and fused.world is not None
        block = fused.world.context_fusion
        assert block is not None
        with torch.no_grad():
            context = baseline.world.condition(images, baseline.proprio(state), text)
            fused_context = fused.world.condition(images, fused.proprio(state), text)
            torch.testing.assert_close(fused_context, context, atol=0, rtol=0)
            torch.testing.assert_close(
                _euler(fused.world, noise, fused_context, 2), _euler(baseline.world, noise, context, 2), atol=0, rtol=0
            )

        optimizer = torch.optim.SGD(block.parameters(), lr=0.1)
        fused.loss(images, state, text, actions, future)["world"].backward()
        for output in (block.self_attn.out_proj, block.linear2):
            grad = output.weight.grad
            assert grad is not None and torch.count_nonzero(grad) > 0
        optimizer.step()
        assert not torch.equal(fused.world.condition(images, fused.proprio(state), text), context)


def test_temporal_identity_mask_and_history_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(32)
        model = WAM("wam", 8, 6, 3, 16, 1, 1, history_length=4)
        images = torch.randn(2, 4, 2, 16, 8)
        state = torch.randn(2, 4, 8)
        times = torch.tensor([[-0.6, -0.4, -0.2, 0.0], [0.0, 0.0, 0.0, 0.0]])
        valid = torch.tensor([[True] * 4, [False, False, False, True]])
        visual, proprio = model.observe(images, state, times, valid)
        torch.testing.assert_close(visual, images[:, -1])
        torch.testing.assert_close(proprio, model.proprio(state[:, -1]))
        assert model.temporal is not None
        optimizer = torch.optim.SGD(model.temporal.parameters(), lr=0.1)
        losses = model.loss(images, state, torch.randn(2, 6), torch.randn(2, 3, 7), visual.detach(), times, valid)
        (losses["world"] + losses["action"]).backward()
        optimizer.step()
        images.requires_grad_()
        state.requires_grad_()
        visual, proprio = model.observe(images, state, times.requires_grad_(), valid)
        for grad in torch.autograd.grad(visual.sum() + proprio.sum(), (images, state, times)):
            assert torch.count_nonzero(grad[0, :-1]) > 0
            assert torch.count_nonzero(grad[1, :-1]) == 0


def test_gated_history_is_independent_and_shared_context_gets_action_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = WAM("wam", 8, 6, 8, 16, 1, 1, history_length=5, shared_fusion=True, action_hz=10)
        images = torch.randn(2, 5, 2, 16, 8)
        state = torch.randn(2, 5, 8)
        text = torch.randn(2, 6)
        times = torch.arange(-4, 1).expand(2, -1) / 10
        valid = torch.tensor([[False, True, True, True, True], [False] * 4 + [True]])
        visual, proprio = model.observe(images, state, times, valid)
        torch.testing.assert_close(visual, images[:, -1])
        torch.testing.assert_close(proprio, model.proprio(state[:, -1]))

        future = torch.randn_like(visual, requires_grad=True)
        loss = model.loss(images, state, text, torch.randn(2, 8, 7), future, times, valid)
        loss["action"].backward()
        assert future.grad is None
        assert model.world is not None and model.world.context_fusion is not None
        grad = model.world.context_fusion.linear2.weight.grad
        assert grad is not None and grad.abs().sum() > 0
        assert all(p.grad is None for p in model.world.blocks.parameters())
        assert model.temporal is not None
        for branch in model.temporal.children():
            gate = branch.gate
            assert isinstance(gate, torch.nn.Parameter)
            assert gate.grad is not None and gate.grad.abs() > 0
            with torch.no_grad():
                gate.fill_(1)

        images.requires_grad_()
        state.requires_grad_()
        visual, proprio = model.observe(images, state, times, valid)
        torch.testing.assert_close(visual[1], images[1, -1])
        torch.testing.assert_close(proprio[1], model.proprio(state[:, -1])[1])
        image_grad = torch.autograd.grad(visual[:, 0].sum(), images)[0]
        assert image_grad[0, 1:-1, 0].abs().sum() > 0
        assert image_grad[:, :, 1].count_nonzero() == 0
        assert image_grad[~valid].count_nonzero() == 0
        state_grad = torch.autograd.grad(proprio.sum(), state)[0]
        assert state_grad[0, 1:-1].abs().sum() > 0
        assert state_grad[~valid].count_nonzero() == 0


def test_paired_pose_commands_preserve_rotation_order_gripper_and_odd_tail():
    commands = torch.tensor([[0.8, 0, 0, 1, 0, 0, -1], [0.8, 0, 0, 0, 1, 0, 1], [0.1, 0, 0, 0, 0, 0, -1]])
    packed = merge_actions(commands)
    torch.testing.assert_close(packed[-1], commands[-1])
    torch.testing.assert_close(packed[0, :3], torch.tensor([1.6, 0, 0]))
    assert packed[0, 5] < 0  # R_y @ R_x，不能直接相加轴角。
    split = expand_actions(packed)
    torch.testing.assert_close(split[:, 6], torch.tensor([1.0, 1, -1, -1]))
    torch.testing.assert_close(merge_actions(split), packed)
