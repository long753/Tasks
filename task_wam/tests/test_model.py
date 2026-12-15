import torch

from task_wam.flow import _euler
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
        assert block is not None and fused.action.context_fusion is None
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
