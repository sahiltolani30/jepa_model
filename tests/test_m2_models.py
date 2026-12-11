"""Unit and numerical contract tests for ACWL M2 neural model components."""

from __future__ import annotations

import copy
import math

import pytest
import torch
from torch import nn

from acwl.contracts.types import ActionSpaceSpec
from acwl.models import (
    ActionConditionedPredictor,
    ActionEncoder,
    PixelEncoder,
    TemporalContextModule,
    WorldModel,
    WorldModelOutput,
    preprocess_rgb_frames,
)


def _assert_no_batchnorm(module: nn.Module) -> None:
    for submodule in module.modules():
        assert not isinstance(
            submodule, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
        ), f"Found forbidden BatchNorm layer: {type(submodule).__name__}"


def test_preprocess_rgb_frames_rank4_and_rank5_and_validation() -> None:
    torch.manual_seed(0)
    raw4 = torch.randint(0, 256, (2, 16, 16, 3), dtype=torch.uint8)
    raw4[0, 0, 0, :] = torch.tensor([0, 128, 255], dtype=torch.uint8)
    out4 = preprocess_rgb_frames(raw4)
    assert out4.shape == (2, 3, 16, 16)
    assert out4.dtype == torch.float32
    assert torch.allclose(out4[0, :, 0, 0], torch.tensor([0.0, 128.0 / 255.0, 1.0]))
    assert float(out4.min()) >= 0.0 and float(out4.max()) <= 1.0

    raw5 = torch.randint(0, 256, (2, 4, 40, 40, 3), dtype=torch.uint8)
    out5 = preprocess_rgb_frames(raw5)
    assert out5.shape == (2, 4, 3, 40, 40)
    assert out5.dtype == torch.float32

    with pytest.raises(TypeError):
        preprocess_rgb_frames(raw4.float())
    with pytest.raises(TypeError):
        preprocess_rgb_frames(raw4.to(torch.int64))
    with pytest.raises(TypeError):
        preprocess_rgb_frames(raw4.to(torch.bool))
    with pytest.raises(ValueError):
        preprocess_rgb_frames(torch.zeros((16, 16, 3), dtype=torch.uint8))
    with pytest.raises(ValueError):
        preprocess_rgb_frames(torch.zeros((1, 1, 1, 16, 16, 3), dtype=torch.uint8))
    with pytest.raises(ValueError):
        preprocess_rgb_frames(torch.zeros((2, 16, 16, 4), dtype=torch.uint8))


def test_pixel_encoder_shapes_equivalence_and_no_batchnorm() -> None:
    torch.manual_seed(1)
    encoder = PixelEncoder(channels=(32, 64, 128, 128), latent_dim=128)
    _assert_no_batchnorm(encoder)

    assert encoder.grid_shape(160, 160) == (10, 10)
    assert encoder.grid_shape(40, 40) == (2, 2)

    minigrid_u8 = torch.randint(0, 256, (2, 160, 160, 3), dtype=torch.uint8)
    minigrid_f32 = preprocess_rgb_frames(minigrid_u8)
    tok_u8 = encoder(minigrid_u8)
    tok_f32 = encoder(minigrid_f32)
    assert tok_u8.shape == (2, 100, 128)
    assert tok_u8.dtype == torch.float32
    assert torch.isfinite(tok_u8).all()
    assert torch.allclose(tok_u8, tok_f32, atol=1e-6)

    toy_u8 = torch.randint(0, 256, (3, 40, 40, 3), dtype=torch.uint8)
    toy_tok = encoder(toy_u8)
    assert toy_tok.shape == (3, 4, 128)
    assert torch.isfinite(toy_tok).all()

    pooled_encoder = PixelEncoder(latent_dim=64, target_grid_size=5)
    assert pooled_encoder.grid_shape(40, 40) == (5, 5)
    assert pooled_encoder(toy_u8).shape == (3, 25, 64)

    with pytest.raises(TypeError):
        encoder(torch.zeros((2, 3, 40, 40), dtype=torch.float64))
    with pytest.raises(ValueError):
        encoder(torch.zeros((2, 12, 12, 3), dtype=torch.uint8))


def test_temporal_context_module_causality_masking_and_gradients() -> None:
    torch.manual_seed(2)
    ctx = TemporalContextModule(latent_dim=32, max_context_length=8, num_heads=4)
    B, K, N, D = 2, 4, 4, 32

    v_seq = torch.randn(B, K, N, D, requires_grad=True)
    prev_actions = torch.randn(B, K - 1, D, requires_grad=True)
    mask = torch.tensor(
        [
            [False, False, True, True],
            [False, True, True, True],
        ],
        dtype=torch.bool,
    )

    z_t = ctx(v_seq, prev_action_embeds=prev_actions, context_mask=mask)
    assert z_t.shape == (B, N, D)
    assert z_t.dtype == torch.float32
    assert torch.isfinite(z_t).all()

    # Mutating masked-out frames and masked-out actions must not alter z_t.
    v_seq_mut = v_seq.detach().clone()
    v_seq_mut[0, :2] += 100.0
    v_seq_mut[1, 0] -= 50.0
    prev_actions_mut = prev_actions.detach().clone()
    prev_actions_mut[0, :2] += 25.0
    prev_actions_mut[1, 0] -= 25.0
    z_t_mut = ctx(v_seq_mut, prev_action_embeds=prev_actions_mut, context_mask=mask)
    assert torch.equal(z_t.detach(), z_t_mut.detach())

    # Single-frame [B, N, D] input works as K=1.
    z_single = ctx(v_seq[:, -1])
    assert z_single.shape == (B, N, D)

    # Gradients reach v_seq, prev_actions, and module parameters.
    loss = z_t.pow(2).mean()
    loss.backward()
    assert v_seq.grad is not None and torch.isfinite(v_seq.grad).all()
    assert float(v_seq.grad[0, :2].abs().sum()) == 0.0
    assert float(v_seq.grad[0, 2:].abs().sum()) > 0.0
    assert prev_actions.grad is not None and float(prev_actions.grad[0, 2].abs().sum()) > 0.0
    assert float(prev_actions.grad[0, :2].abs().sum()) == 0.0
    for name, p in ctx.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad for {name}"

    # Rejects invalid final context position or non-bool mask.
    bad_mask = mask.clone()
    bad_mask[0, -1] = False
    with pytest.raises(ValueError):
        ctx(v_seq.detach(), context_mask=bad_mask)
    with pytest.raises(TypeError):
        ctx(v_seq.detach(), context_mask=mask.to(torch.int64))


def test_action_encoder_validation_distinguishability_and_agnostic_invariance() -> None:
    torch.manual_seed(3)
    spec = ActionSpaceSpec(
        space_type="Discrete",
        n=5,
        start=0,
        action_names=("up", "right", "down", "left", "pickup"),
    )
    enc = ActionEncoder.from_action_space_spec(spec, embed_dim=16, out_dim=32)

    for dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        tok1d = torch.tensor([0, 1, 2, 3, 4], dtype=dtype)
        out1d = enc(tok1d)
        assert out1d.shape == (5, 32)
        assert out1d.dtype == torch.float32
        assert not torch.allclose(out1d[0], out1d[1])

    tok2d = torch.tensor([[0, 1, 2], [4, 3, 0]], dtype=torch.int64)
    out2d = enc(tok2d)
    assert out2d.shape == (2, 3, 32)

    # Masked positions allow arbitrary out-of-range padding and produce zero output.
    tok_masked = torch.tensor([[0, 99], [4, -1]], dtype=torch.int64)
    valid_mask = torch.tensor([[True, False], [True, False]], dtype=torch.bool)
    out_masked = enc(tok_masked, valid_mask=valid_mask)
    assert torch.equal(out_masked[:, 1], torch.zeros(2, 32))

    # Rejects non-integer dtypes and out-of-range valid actions.
    for bad_dtype in (torch.bool, torch.float32, torch.float64, torch.complex64):
        with pytest.raises(TypeError):
            enc(torch.zeros((2, 2), dtype=bad_dtype))
    with pytest.raises(ValueError):
        enc(torch.tensor([-1, 0], dtype=torch.int64))
    with pytest.raises(ValueError):
        enc(torch.tensor([0, 5], dtype=torch.int64))

    # Action-agnostic baseline produces identical outputs regardless of action values/order.
    agnostic = ActionEncoder.from_action_space_spec(
        spec, embed_dim=16, out_dim=32, action_agnostic=True
    )
    a_seq1 = torch.tensor([[0, 1, 2, 3], [4, 3, 2, 1]], dtype=torch.int64)
    a_seq2 = torch.tensor([[4, 4, 0, 2], [1, 0, 3, 4]], dtype=torch.int64)
    out_ag1 = agnostic(a_seq1)
    out_ag2 = agnostic(a_seq2)
    assert out_ag1.shape == (2, 4, 32)
    assert out_ag1.dtype == torch.float32
    assert torch.equal(out_ag1, out_ag2)


def test_dynamics_predictor_recursive_rollout_causality_and_order_sensitivity() -> None:
    torch.manual_seed(4)
    predictor = ActionConditionedPredictor(latent_dim=32, hidden_dim=64)
    B, N, H, D = 2, 4, 4, 32
    grid = (2, 2)

    z_start = torch.randn(B, N, D, requires_grad=True)
    action_embeds = torch.randn(B, H, D, requires_grad=True)

    rollout = predictor.rollout(z_start, action_embeds, grid_shape=grid)
    assert rollout.shape == (B, H, N, D)
    assert rollout.dtype == torch.float32
    assert torch.isfinite(rollout).all()

    # Recursive check: step k+1 consumes rollout[:, k], NOT z_start.
    step0 = predictor.step(z_start, action_embeds[:, 0], grid_shape=grid)
    step1_recursive = predictor.step(step0, action_embeds[:, 1], grid_shape=grid)
    step1_non_recursive = predictor.step(z_start, action_embeds[:, 1], grid_shape=grid)
    assert torch.allclose(rollout[:, 0], step0, atol=1e-6)
    assert torch.allclose(rollout[:, 1], step1_recursive, atol=1e-6)
    assert not torch.allclose(rollout[:, 1], step1_non_recursive)

    # Future step-k causality: perturbing action at k=2 must not alter steps 0 or 1.
    action_embeds_fut = action_embeds.detach().clone()
    action_embeds_fut[:, 2] += 5.0
    rollout_fut = predictor.rollout(z_start.detach(), action_embeds_fut, grid_shape=grid)
    assert torch.equal(rollout[:, :2].detach(), rollout_fut[:, :2].detach())
    assert not torch.allclose(rollout[:, 2:].detach(), rollout_fut[:, 2:].detach())

    # Sequence order sensitivity: swapping action 0 and action 1 changes final output.
    action_embeds_swapped = action_embeds.detach().clone()
    action_embeds_swapped[:, 0] = action_embeds.detach()[:, 1]
    action_embeds_swapped[:, 1] = action_embeds.detach()[:, 0]
    rollout_swapped = predictor.rollout(z_start.detach(), action_embeds_swapped, grid_shape=grid)
    assert not torch.allclose(rollout[:, -1].detach(), rollout_swapped[:, -1].detach())

    # Gradient reaches z_start, action_embeds, and predictor weights.
    rollout.pow(2).mean().backward()
    assert z_start.grad is not None and torch.isfinite(z_start.grad).all()
    assert action_embeds.grad is not None and torch.isfinite(action_embeds.grad).all()
    for name, p in predictor.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad for {name}"

    with pytest.raises(ValueError):
        predictor.step(z_start.detach(), action_embeds.detach()[:, 0], grid_shape=(3, 2))


def test_world_model_ema_isolation_gradients_and_synthetic_step() -> None:
    torch.manual_seed(5)
    model = WorldModel(
        num_actions=4,
        channels=(16, 32, 32, 32),
        latent_dim=32,
        predictor_hidden_dim=64,
        action_embed_dim=16,
    )
    _assert_no_batchnorm(model)
    model.train(True)
    model.assert_target_isolated()

    B, K, H = 2, 3, 3
    context_obs = torch.randint(0, 256, (B, K, 40, 40, 3), dtype=torch.uint8)
    context_actions = torch.randint(0, 4, (B, K - 1), dtype=torch.int64)
    context_mask = torch.tensor([[False, True, True], [True, True, True]], dtype=torch.bool)
    rollout_actions = torch.randint(0, 4, (B, H), dtype=torch.int64)
    target_obs = torch.randint(0, 256, (B, H, 40, 40, 3), dtype=torch.uint8)

    out = model(
        context_obs_hwc=context_obs,
        rollout_actions=rollout_actions,
        target_obs_hwc=target_obs,
        context_actions=context_actions,
        context_mask=context_mask,
    )
    assert isinstance(out, WorldModelOutput)
    assert out.z_context.shape == (B, 4, 32)
    assert out.pred_latents.shape == (B, H, 4, 32)
    assert out.target_latents is not None
    assert out.target_latents.shape == (B, H, 4, 32)
    assert out.target_latents.grad_fn is None
    assert out.action_embeds.shape == (B, H, 32)

    # Loss & gradient isolation check.
    loss = torch.nn.functional.smooth_l1_loss(out.pred_latents, out.target_latents)
    loss.backward()
    model.assert_target_isolated()

    online_names = {
        name for name, p in model.named_parameters() if not name.startswith("target_encoder.")
    }
    assert len(model.online_parameters()) == len(online_names)
    for name, param in model.named_parameters():
        if name.startswith("target_encoder."):
            assert param.grad is None
            assert not param.requires_grad
        elif name != "action_encoder.agnostic_embed":
            assert param.grad is not None, f"Missing grad on online param {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"

    # Verify exact EMA math and L2 parameter distance.
    optimizer = torch.optim.AdamW(model.online_parameters(), lr=1e-2)
    old_target = copy.deepcopy(model.target_encoder.state_dict())
    optimizer.step()
    optimizer.zero_grad()

    decay = 0.9
    dist = model.ema_update(decay)
    assert math.isfinite(dist) and dist > 0.0
    model.assert_target_isolated()

    sq_expected = 0.0
    for name, p_on in model.online_encoder.named_parameters():
        p_tgt = dict(model.target_encoder.named_parameters())[name]
        expected_tgt = decay * old_target[name] + (1.0 - decay) * p_on.detach()
        assert torch.allclose(p_tgt.detach(), expected_tgt, atol=1e-6)
        sq_expected += float((p_on.detach() - p_tgt.detach()).pow(2).sum())
    assert math.isclose(dist, math.sqrt(sq_expected), rel_tol=1e-5, abs_tol=1e-6)

    for bad_decay in (True, -0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises((TypeError, ValueError)):
            model.ema_update(bad_decay)  # type: ignore[arg-type]

    model.sync_target()
    assert model.ema_update(0.99) < 1e-5
    assert model.ema_update(0.0) == 0.0
    model.assert_target_isolated()


def test_world_model_variants_minigrid_shape_k1_and_action_agnostic() -> None:
    torch.manual_seed(6)
    spec = ActionSpaceSpec(space_type="Discrete", n=7, start=0)

    # MiniGrid 160x160x3 -> N=100, K=1 with [B, 0] context_actions and target_obs=None
    wm = WorldModel.from_action_space_spec(
        spec,
        channels=(16, 32, 32, 32),
        latent_dim=32,
        predictor_hidden_dim=32,
        action_embed_dim=16,
    )
    obs_mg = torch.randint(0, 256, (2, 1, 160, 160, 3), dtype=torch.uint8)
    empty_ctx_actions = torch.zeros((2, 0), dtype=torch.int64)
    roll_actions = torch.randint(0, 7, (2, 4), dtype=torch.int64)
    out_mg = wm(
        context_obs_hwc=obs_mg,
        rollout_actions=roll_actions,
        target_obs_hwc=None,
        context_actions=empty_ctx_actions,
    )
    assert out_mg.z_context.shape == (2, 100, 32)
    assert out_mg.pred_latents.shape == (2, 4, 100, 32)
    assert out_mg.target_latents is None
    assert out_mg.action_embeds.shape == (2, 4, 32)

    # encode_online, encode_target, encode_context, rollout_from_latent consistency
    z_ctx = wm.encode_context(obs_mg[:, 0])
    assert torch.allclose(z_ctx, out_mg.z_context, atol=1e-6)
    v_on = wm.encode_online(obs_mg[:, 0])
    v_tgt = wm.encode_target(obs_mg[:, 0])
    assert v_on.shape == (2, 100, 32)
    assert v_tgt.shape == (2, 100, 32)
    assert v_tgt.grad_fn is None
    assert torch.allclose(v_on, v_tgt, atol=1e-6)
    roll = wm.rollout_from_latent(z_ctx, roll_actions, grid_shape=(10, 10))
    assert torch.allclose(roll, out_mg.pred_latents, atol=1e-6)

    # Action-agnostic WorldModel must be invariant to rollout action IDs and shuffling.
    wm_ag = WorldModel.from_action_space_spec(
        spec,
        channels=(16, 32, 32, 32),
        latent_dim=32,
        predictor_hidden_dim=32,
        action_embed_dim=16,
        action_agnostic=True,
    )
    obs_toy = torch.randint(0, 256, (2, 2, 40, 40, 3), dtype=torch.uint8)
    ctx_a1 = torch.tensor([[0], [1]], dtype=torch.int64)
    ctx_a2 = torch.tensor([[6], [5]], dtype=torch.int64)
    roll_a1 = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 0]], dtype=torch.int64)
    roll_a2 = torch.tensor([[6, 5, 4, 3], [2, 1, 0, 6]], dtype=torch.int64)
    out_ag1 = wm_ag(obs_toy, roll_a1, context_actions=ctx_a1)
    out_ag2 = wm_ag(obs_toy, roll_a2, context_actions=ctx_a2)
    assert torch.equal(out_ag1.z_context, out_ag2.z_context)
    assert torch.equal(out_ag1.pred_latents, out_ag2.pred_latents)
    assert torch.equal(out_ag1.action_embeds, out_ag2.action_embeds)
