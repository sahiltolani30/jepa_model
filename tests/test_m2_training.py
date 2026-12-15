"""Unit and component tests for M2 training, losses, EMA, metrics, dataset, and checkpointing."""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from acwl.data.storage import EpisodeKey, EpisodeReplayStore
from acwl.training import (
    InvalidBatchError,
    M2SequenceBatch,
    M2Trainer,
    NonFiniteTrainingError,
    ReplaySequenceSampler,
    TrainerConfig,
    check_finite_loss_and_grads,
    compute_horizon_weights,
    compute_latent_diagnostics,
    compute_world_model_loss,
    detect_collapse,
    ema_parameter_distance,
    load_checkpoint,
    masked_huber_prediction_loss,
    save_checkpoint,
    sync_target_network,
    update_ema,
    vicreg_collapse_regularizer,
)


def _make_frame(val: int, height: int = 8, width: int = 8) -> np.ndarray:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[..., 0] = val % 256
    arr[..., 1] = (val * 3 + 7) % 256
    arr[..., 2] = (val * 5 + 13) % 256
    return arr


def _add_contiguous_episode(
    store: EpisodeReplayStore,
    *,
    env_id: str,
    run_id: str,
    episode_id: int,
    length: int,
    base_val: int,
    terminated_last: bool = False,
    truncated_last: bool = False,
    height: int = 8,
    width: int = 8,
    start_step: int = 0,
    num_actions: int = 4,
) -> list[np.ndarray]:
    frames = [_make_frame(base_val + i, height=height, width=width) for i in range(length + 1)]
    for i in range(length):
        is_last = i == length - 1
        store.add_transition(
            env_id=env_id,
            run_id=run_id,
            episode_id=episode_id,
            step_id=start_step + i,
            seed=100 + episode_id,
            obs_rgb=frames[i],
            next_obs_rgb=frames[i + 1],
            action_native=(i + episode_id) % num_actions,
            action_token=(i + episode_id) % num_actions,
            action_repeat=1,
            reward=1.0 if (is_last and terminated_last) else 0.0,
            terminated=bool(is_last and terminated_last),
            truncated=bool(is_last and truncated_last),
        )
    return frames


@dataclass
class _DummyWorldModelOutput:
    z_context: torch.Tensor
    pred_latents: torch.Tensor
    target_latents: torch.Tensor | None
    action_embeds: torch.Tensor


class _TinyOnlineEncoder(nn.Module):
    def __init__(self, latent_dim: int = 8) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, latent_dim, kernel_size=4, stride=4)
        self.norm = nn.GroupNorm(2, latent_dim)
        self.register_buffer("step_counter", torch.zeros(1, dtype=torch.int64))

    def forward(self, obs_hwc: torch.Tensor) -> torch.Tensor:
        x = obs_hwc.to(dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        h = F.gelu(self.norm(self.conv(x)))
        bsz, dim, gh, gw = h.shape
        return h.permute(0, 2, 3, 1).reshape(bsz, gh * gw, dim)


class _DummyWorldModel(nn.Module):
    """Minimal WorldModelProtocol-compatible module for isolated M2Trainer tests."""

    def __init__(self, num_actions: int = 4, latent_dim: int = 8) -> None:
        super().__init__()
        self.online_encoder = _TinyOnlineEncoder(latent_dim=latent_dim)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        sync_target_network(self.online_encoder, self.target_encoder)

        self.action_encoder = nn.Embedding(num_actions, latent_dim)
        self.action_encoder.num_actions = num_actions  # type: ignore[attr-defined]
        self.context_proj = nn.Linear(latent_dim, latent_dim)
        self.predictor = nn.Linear(latent_dim * 2, latent_dim)

    def train(self, mode: bool = True) -> _DummyWorldModel:
        super().train(mode)
        self.target_encoder.eval()
        return self

    def online_parameters(self) -> list[nn.Parameter]:
        return [
            *self.online_encoder.parameters(),
            *self.action_encoder.parameters(),
            *self.context_proj.parameters(),
            *self.predictor.parameters(),
        ]

    def ema_update(self, decay: float) -> float:
        return update_ema(self.online_encoder, self.target_encoder, decay)

    def forward(
        self,
        context_obs_hwc: torch.Tensor,
        rollout_actions: torch.Tensor,
        target_obs_hwc: torch.Tensor | None = None,
        context_actions: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> _DummyWorldModelOutput:
        bsz, ctx_len, h_img, w_img, c_img = context_obs_hwc.shape
        v_flat = self.online_encoder(context_obs_hwc.reshape(bsz * ctx_len, h_img, w_img, c_img))
        n_tok, dim = v_flat.shape[1], v_flat.shape[2]
        v_seq = v_flat.reshape(bsz, ctx_len, n_tok, dim)
        if context_mask is not None:
            weights = context_mask.to(dtype=v_seq.dtype).unsqueeze(-1).unsqueeze(-1)
            pooled_ctx = (v_seq * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        else:
            pooled_ctx = v_seq.mean(dim=1)
        z_context = self.context_proj(pooled_ctx)

        action_embeds = self.action_encoder(rollout_actions)
        horizon = rollout_actions.shape[1]
        z_cur = z_context
        preds: list[torch.Tensor] = []
        for h_idx in range(horizon):
            a_exp = action_embeds[:, h_idx].unsqueeze(1).expand(-1, n_tok, -1)
            z_cur = z_cur + self.predictor(torch.cat([z_cur, a_exp], dim=-1))
            preds.append(z_cur)
        pred_latents = torch.stack(preds, dim=1)

        target_latents: torch.Tensor | None = None
        if target_obs_hwc is not None:
            with torch.no_grad():
                t_flat = self.target_encoder(
                    target_obs_hwc.reshape(bsz * horizon, h_img, w_img, c_img)
                )
                target_latents = t_flat.reshape(bsz, horizon, n_tok, dim).detach()

        return _DummyWorldModelOutput(
            z_context=z_context,
            pred_latents=pred_latents,
            target_latents=target_latents,
            action_embeds=action_embeds,
        )


# ---------------------------------------------------------------------------
# 1. EMA tests
# ---------------------------------------------------------------------------


def test_ema_sync_update_numeric_and_buffers() -> None:
    class Mod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor([2.0, -4.0], dtype=torch.float32))
            self.register_buffer("fbuf", torch.tensor([10.0, 20.0], dtype=torch.float32))
            self.register_buffer("ibuf", torch.tensor([5], dtype=torch.int64))

    online = Mod()
    target = Mod()
    with torch.no_grad():
        target.w.fill_(100.0)
        target.fbuf.fill_(100.0)
        target.ibuf.fill_(99)

    sync_target_network(online, target)
    assert not target.training
    assert all(not p.requires_grad for p in target.parameters())
    assert torch.allclose(target.w, online.w)
    assert torch.allclose(target.fbuf, online.fbuf)
    assert torch.equal(target.ibuf, online.ibuf)
    assert ema_parameter_distance(online, target) == pytest.approx(0.0)

    with torch.no_grad():
        online.w.copy_(torch.tensor([6.0, 0.0]))
        online.fbuf.copy_(torch.tensor([20.0, 30.0]))
        online.ibuf.copy_(torch.tensor([12]))

    decay = 0.75
    dist = update_ema(online, target, decay)
    expected_w = decay * torch.tensor([2.0, -4.0]) + (1.0 - decay) * torch.tensor([6.0, 0.0])
    expected_fbuf = decay * torch.tensor([10.0, 20.0]) + (1.0 - decay) * torch.tensor([20.0, 30.0])
    expected_dist = float(torch.linalg.vector_norm(online.w - expected_w).item())

    assert torch.allclose(target.w, expected_w)
    assert torch.allclose(target.fbuf, expected_fbuf)
    assert torch.equal(target.ibuf, torch.tensor([12]))
    assert dist == pytest.approx(expected_dist, rel=1e-6)
    assert not target.training
    assert all(not p.requires_grad for p in target.parameters())

    for bad_decay in (True, False, "0.9"):
        with pytest.raises(TypeError):
            update_ema(online, target, bad_decay)  # type: ignore[arg-type]
    for bad_val in (-0.1, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            update_ema(online, target, bad_val)


# ---------------------------------------------------------------------------
# 2. Loss & horizon weight tests
# ---------------------------------------------------------------------------


def test_compute_horizon_weights_and_validation() -> None:
    w_default = compute_horizon_weights(4)
    expected = torch.tensor([1.0, 0.5, 1.0 / 3.0, 0.25], dtype=torch.float32)
    expected = expected / expected.sum()
    assert torch.allclose(w_default, expected, atol=1e-6)
    assert float(w_default.sum().item()) == pytest.approx(1.0)

    w_custom = compute_horizon_weights(3, [2.0, 1.0, 1.0])
    assert torch.allclose(w_custom, torch.tensor([0.5, 0.25, 0.25]))

    with pytest.raises(ValueError):
        compute_horizon_weights(0)
    with pytest.raises(TypeError):
        compute_horizon_weights(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_horizon_weights(3, [1.0, 1.0])
    with pytest.raises(ValueError):
        compute_horizon_weights(3, [1.0, -0.1, 1.0])
    with pytest.raises(ValueError):
        compute_horizon_weights(3, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        compute_horizon_weights(2, [1.0, float("nan")])
    with pytest.raises(TypeError):
        compute_horizon_weights(2, [True, 1.0])  # type: ignore[list-item]


def test_masked_huber_manual_numeric_and_masking() -> None:
    # Unnormalized manual check: B=2, H=2, N=1, D=2
    pred = torch.tensor(
        [
            [[[0.0, 2.0]], [[3.0, 3.0]]],
            [[[1.0, 1.0]], [[99.0, 99.0]]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    target = torch.tensor(
        [
            [[[0.0, 0.0]], [[0.0, 0.0]]],
            [[[0.0, 0.0]], [[0.0, 0.0]]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    valid_mask = torch.tensor([[True, True], [True, False]], dtype=torch.bool)
    weights = torch.tensor([0.75, 0.25], dtype=torch.float32)

    # delta=1.0:
    # h=0, b=0: |0|=0 -> 0; |2|=2 >= 1 -> 2 - 0.5 = 1.5 -> mean over D = 0.75
    # h=0, b=1: |1|=1 >= 1 -> 0.5; |1|=1 -> 0.5 -> mean over D = 0.5
    # h=0 masked mean = (0.75 + 0.5) / 2 = 0.625
    # h=1, b=0: |3|=3 -> 2.5; |3|=3 -> 2.5 -> mean over D = 2.5
    # h=1, b=1: masked out!
    # h=1 masked mean = 2.5
    # total = 0.75 * 0.625 + 0.25 * 2.5 = 0.46875 + 0.625 = 1.09375
    res = masked_huber_prediction_loss(
        pred, target, valid_mask, weights, delta=1.0, normalize_features=False
    )
    assert res.valid_counts == (2, 1)
    assert res.per_horizon[0] == pytest.approx(0.625)
    assert res.per_horizon[1] == pytest.approx(2.5)
    assert float(res.one_step_loss.item()) == pytest.approx(0.625)
    assert float(res.total.item()) == pytest.approx(1.09375)

    # Verify stop-gradient on target and active grad on pred
    res.total.backward()
    assert pred.grad is not None
    assert target.grad is None

    # Inactive horizon h=1 completely masked out -> renormalizes active weights over h=0 only
    mask_h0_only = torch.tensor([[True, False], [True, False]], dtype=torch.bool)
    res_h0 = masked_huber_prediction_loss(
        pred.detach(), target.detach(), mask_h0_only, weights, delta=1.0, normalize_features=False
    )
    assert res_h0.valid_counts == (2, 0)
    assert float(res_h0.total.item()) == pytest.approx(0.625)

    # Feature-normalized check matches explicit F.layer_norm + F.smooth_l1_loss
    p2 = torch.randn(3, 2, 4, 8)
    t2 = torch.randn(3, 2, 4, 8)
    m2 = torch.tensor([[True, True], [True, False], [True, True]], dtype=torch.bool)
    res_norm = masked_huber_prediction_loss(
        p2, t2, m2, [0.6, 0.4], delta=0.5, normalize_features=True
    )
    pn = F.layer_norm(p2, (8,))
    tn = F.layer_norm(t2, (8,))
    elem = F.smooth_l1_loss(pn, tn, reduction="none", beta=0.5).mean(dim=(-2, -1))
    l0 = elem[:, 0][m2[:, 0]].mean()
    l1 = elem[:, 1][m2[:, 1]].mean()
    expected_norm = 0.6 * l0 + 0.4 * l1
    assert float(res_norm.total.item()) == pytest.approx(float(expected_norm.item()), rel=1e-6)

    # Validation checks on valid_mask
    with pytest.raises(ValueError):
        masked_huber_prediction_loss(p2, t2, torch.ones(3, 2, dtype=torch.int64), [0.6, 0.4])
    with pytest.raises(ValueError):
        masked_huber_prediction_loss(p2, t2, torch.ones(3, 3, dtype=torch.bool), [0.6, 0.4])
    with pytest.raises(ValueError):
        masked_huber_prediction_loss(p2, t2, torch.zeros(3, 2, dtype=torch.bool), [0.6, 0.4])


def test_vicreg_and_world_model_loss() -> None:
    # Collapsed constant representations should produce positive var_loss and gradients on z_context
    z_const = torch.ones((4, 3, 6), dtype=torch.float32, requires_grad=True)
    reg = vicreg_collapse_regularizer(z_const, gamma=1.0, lambda_var=0.05, lambda_cov=0.01)
    assert float(reg.var_loss.item()) > 0.9
    assert float(reg.cov_loss.item()) == pytest.approx(0.0)
    reg.total.backward()
    assert z_const.grad is not None
    assert torch.isfinite(z_const.grad).all()

    # B < 2 or zero lambdas safely return finite zeros
    z_b1 = torch.randn(1, 3, 6)
    reg_b1 = vicreg_collapse_regularizer(z_b1)
    assert float(reg_b1.total.item()) == 0.0
    reg_zero = vicreg_collapse_regularizer(torch.randn(4, 3, 6), lambda_var=0.0, lambda_cov=0.0)
    assert float(reg_zero.total.item()) == 0.0

    # Combined world model loss
    z_ctx = torch.randn(4, 3, 6, requires_grad=True)
    pred = torch.randn(4, 2, 3, 6, requires_grad=True)
    target = torch.randn(4, 2, 3, 6, requires_grad=True)
    mask = torch.ones(4, 2, dtype=torch.bool)
    wm_loss = compute_world_model_loss(
        z_ctx,
        pred,
        target,
        mask,
        one_step_weight=0.5,
        lambda_var=0.05,
        lambda_cov=0.01,
    )
    expected_total = wm_loss.pred_loss + 0.5 * wm_loss.one_step_loss + wm_loss.reg_total
    assert float(wm_loss.total.item()) == pytest.approx(float(expected_total.item()), rel=1e-6)
    wm_loss.total.backward()
    assert z_ctx.grad is not None and pred.grad is not None and target.grad is None


# ---------------------------------------------------------------------------
# 3. Metrics & diagnostics tests
# ---------------------------------------------------------------------------


def test_diagnostics_finite_guards_and_collapse_detection() -> None:
    # Healthy non-collapsed batch
    torch.manual_seed(0)
    z_healthy = torch.randn(16, 4, 8)
    pred = torch.randn(16, 3, 4, 8)
    target = torch.randn(16, 3, 4, 8)
    mask = torch.ones(16, 3, dtype=torch.bool)
    diag = compute_latent_diagnostics(z_healthy, pred, target, mask)
    expected_keys = {
        "latent_mean",
        "latent_std_min",
        "latent_std_mean",
        "latent_var_mean",
        "near_zero_std_frac",
        "off_diag_cov_mean",
        "effective_rank",
        "pred_norm_mean",
        "target_norm_mean",
        "cross_obs_var",
        "num_valid_steps",
    }
    assert set(diag.keys()) == expected_keys
    assert diag["num_valid_steps"] == 48.0
    assert diag["effective_rank"] > 3.0
    assert detect_collapse(diag) == []

    # Collapsed constant batch triggers warnings
    z_dead = torch.zeros(8, 4, 8)
    diag_dead = compute_latent_diagnostics(z_dead, torch.zeros_like(pred[:8]), target[:8], mask[:8])
    warnings = detect_collapse(diag_dead)
    assert len(warnings) >= 3

    # check_finite_loss_and_grads
    lin = nn.Linear(4, 2)
    x = torch.ones(2, 4)
    loss = lin(x).sum()
    loss.backward()
    gnorm = check_finite_loss_and_grads(loss, lin)
    assert gnorm > 0.0 and math.isfinite(gnorm)

    with pytest.raises(NonFiniteTrainingError):
        check_finite_loss_and_grads(torch.tensor(float("nan")), lin)

    with torch.no_grad():
        lin.weight.grad.fill_(float("inf"))  # type: ignore[union-attr]
    with pytest.raises(NonFiniteTrainingError):
        check_finite_loss_and_grads(loss, lin)


# ---------------------------------------------------------------------------
# 4. Dataset sampler causality & EpisodeKey isolation tests
# ---------------------------------------------------------------------------


def test_replay_sequence_sampler_causality_boundaries_and_isolation(tmp_path: Path) -> None:
    store = EpisodeReplayStore(tmp_path / "replay")
    # Episode (env_a, run1, 0): length 5, ends with terminated=True
    ep0_frames = _add_contiguous_episode(
        store, env_id="env_a", run_id="run1", episode_id=0, length=5, base_val=10, terminated_last=True
    )
    # Episode (env_a, run2, 0): length 3, ends with truncated=True (same integer episode_id, different run_id!)
    ep1_frames = _add_contiguous_episode(
        store, env_id="env_a", run_id="run2", episode_id=0, length=3, base_val=100, truncated_last=True
    )
    # Episode (env_a, run1, 1): gapped episode (step 0..1 then step 5..6)
    _add_contiguous_episode(
        store, env_id="env_a", run_id="run1", episode_id=1, length=2, base_val=200, start_step=0
    )
    _add_contiguous_episode(
        store, env_id="env_a", run_id="run1", episode_id=1, length=2, base_val=230, start_step=5
    )

    k0: EpisodeKey = ("env_a", "run1", 0)
    k1: EpisodeKey = ("env_a", "run2", 0)
    k2: EpisodeKey = ("env_a", "run1", 1)

    sampler = ReplaySequenceSampler(store, context_length=3, horizon=4)
    # Total transitions = 5 + 3 + 2 + 2 = 12
    assert len(sampler) == 12
    assert sampler.episode_keys == tuple(sorted([k0, k1, k2]))

    # Iterate deterministically through every single anchor window
    all_batches = list(sampler.iter_batches(batch_size=12, shuffle=False))
    assert len(all_batches) == 1
    batch = all_batches[0]
    assert isinstance(batch, M2SequenceBatch)
    assert batch.context_obs.shape == (12, 3, 8, 8, 3)
    assert batch.context_actions.shape == (12, 2)
    assert batch.context_mask.shape == (12, 3)
    assert batch.rollout_actions.shape == (12, 4)
    assert batch.target_obs.shape == (12, 4, 8, 8, 3)
    assert batch.valid_mask.shape == (12, 4)

    # Canonical order: ("env_a", "run1", 0) first (5 items), then ("env_a", "run1", 1) (4 items), then ("env_a", "run2", 0) (3 items)
    # Index 0: start of ep0 (t=0) -> left-padded context_mask = [False, False, True], context_actions = [0, 0]
    assert batch.episode_keys[0] == k0
    assert batch.context_mask[0].tolist() == [False, False, True]
    assert np.array_equal(batch.context_obs[0, 2].numpy(), ep0_frames[0])
    assert batch.context_obs[0, 0].sum().item() == 0
    assert batch.context_obs[0, 1].sum().item() == 0
    assert batch.context_actions[0].tolist() == [0, 0]
    assert batch.valid_mask[0].tolist() == [True, True, True, True]
    assert batch.step_ids[0].tolist() == [0, 1, 2, 3]
    # Check target_obs[0, 0] == ep0_frames[1] (next obs after step 0)
    assert np.array_equal(batch.target_obs[0, 0].numpy(), ep0_frames[1])

    # Index 3: anchor at step_id=3 in ep0 (length 5 -> remaining steps 3, 4 => 2 valid rollout steps)
    assert batch.context_mask[3].tolist() == [True, True, True]
    assert np.array_equal(batch.context_obs[3, 0].numpy(), ep0_frames[1])
    assert np.array_equal(batch.context_obs[3, 1].numpy(), ep0_frames[2])
    assert np.array_equal(batch.context_obs[3, 2].numpy(), ep0_frames[3])
    assert batch.valid_mask[3].tolist() == [True, True, False, False]
    assert batch.terminated[3].tolist() == [False, True, False, False]
    assert batch.truncated[3].tolist() == [False, False, False, False]
    assert batch.step_ids[3].tolist() == [3, 4, -1, -1]

    # Index 7: start of second chain (step_id=5) in gapped episode k2 -> context resets, no leakage from step 1!
    assert batch.episode_keys[7] == k2
    assert batch.context_mask[7].tolist() == [False, False, True]
    assert batch.step_ids[7].tolist() == [5, 6, -1, -1]

    # Index 11: final step of truncated episode k1 -> truncated=True, terminated=False
    assert batch.episode_keys[11] == k1
    assert batch.valid_mask[11].tolist() == [True, False, False, False]
    assert batch.terminated[11].tolist() == [False, False, False, False]
    assert batch.truncated[11].tolist() == [True, False, False, False]
    assert np.array_equal(batch.target_obs[11, 0].numpy(), ep1_frames[3])

    # EpisodeKey filtering isolation
    train_keys, val_keys = store.train_val_episode_key_split(val_fraction=0.34, seed=42)
    train_sampler = ReplaySequenceSampler(store, context_length=2, horizon=2, episode_keys=train_keys)
    val_sampler = ReplaySequenceSampler(store, context_length=2, horizon=2, episode_keys=val_keys)
    assert set(train_sampler.episode_keys).isdisjoint(set(val_sampler.episode_keys))

    sampled = train_sampler.sample_batch(4, np.random.default_rng(7))
    assert all(k in train_keys for k in sampled.episode_keys)

    # Empty filter raises ValueError
    with pytest.raises(ValueError):
        ReplaySequenceSampler(store, context_length=2, horizon=2, exclude_episode_keys=[k0, k1, k2])

    # Mixed resolution rejection
    _add_contiguous_episode(
        store, env_id="env_b", run_id="run1", episode_id=0, length=2, base_val=50, height=12, width=12
    )
    with pytest.raises(ValueError, match="Mixed observation resolutions"):
        ReplaySequenceSampler(store, context_length=2, horizon=2)


# ---------------------------------------------------------------------------
# 5. Checkpoint tests
# ---------------------------------------------------------------------------


def test_checkpoint_roundtrip_validation_and_no_silent_overwrite(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model_a = _DummyWorldModel(num_actions=4, latent_dim=8)
    opt_a = torch.optim.AdamW(model_a.online_parameters(), lr=1e-3)
    sched_a = torch.optim.lr_scheduler.StepLR(opt_a, step_size=2, gamma=0.5)

    # Run a dummy step so optimizer state is populated
    ctx = torch.randint(0, 255, (2, 2, 8, 8, 3), dtype=torch.uint8)
    acts = torch.zeros((2, 2), dtype=torch.int64)
    tgt = torch.randint(0, 255, (2, 2, 8, 8, 3), dtype=torch.uint8)
    out = model_a(ctx, acts, tgt)
    loss = out.pred_latents.pow(2).mean()
    opt_a.zero_grad()
    loss.backward()
    opt_a.step()
    sched_a.step()
    model_a.ema_update(0.9)

    ckpt_path = tmp_path / "ckpt.pt"
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    saved = save_checkpoint(
        ckpt_path,
        world_model=model_a,
        optimizer=opt_a,
        scheduler=sched_a,
        step=5,
        config={"lr": 1e-3},
        split_metadata={"train": [("e", "r", 0)]},
        extra={"note": "m2"},
    )
    assert saved == ckpt_path

    # No silent overwrite
    with pytest.raises(FileExistsError):
        save_checkpoint(
            ckpt_path,
            world_model=model_a,
            optimizer=opt_a,
            step=6,
            config={},
            split_metadata={},
            overwrite=False,
        )

    # Corrupt RNG state then verify restore_rng brings back identical stream
    expected_py = random.random()
    expected_np = float(np.random.random())
    expected_torch = float(torch.rand(1).item())

    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)

    model_b = _DummyWorldModel(num_actions=4, latent_dim=8)
    opt_b = torch.optim.AdamW(model_b.online_parameters(), lr=1e-3)
    sched_b = torch.optim.lr_scheduler.StepLR(opt_b, step_size=2, gamma=0.5)

    meta = load_checkpoint(
        ckpt_path, world_model=model_b, optimizer=opt_b, scheduler=sched_b, restore_rng=True
    )
    assert meta["step"] == 5
    assert meta["config"] == {"lr": 1e-3}
    assert meta["extra"] == {"note": "m2"}
    assert random.random() == pytest.approx(expected_py)
    assert float(np.random.random()) == pytest.approx(expected_np)
    assert float(torch.rand(1).item()) == pytest.approx(expected_torch)

    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        out_a = model_a(ctx, acts, tgt)
        out_b = model_b(ctx, acts, tgt)
    assert torch.equal(out_a.pred_latents, out_b.pred_latents)
    assert torch.equal(out_a.target_latents, out_b.target_latents)  # type: ignore[arg-type]

    # Incompatible model fails BEFORE mutating target model
    bad_model = _DummyWorldModel(num_actions=7, latent_dim=16)
    bad_before = {k: v.clone() for k, v in bad_model.state_dict().items()}
    with pytest.raises(ValueError, match="Shape mismatch"):
        load_checkpoint(ckpt_path, world_model=bad_model, restore_rng=False)
    for k, v in bad_model.state_dict().items():
        assert torch.equal(v, bad_before[k])


# ---------------------------------------------------------------------------
# 6. M2Trainer train_step, evaluate invariance, train() + resume tests
# ---------------------------------------------------------------------------


def test_trainer_step_eval_invariance_and_train_loop(tmp_path: Path) -> None:
    store = EpisodeReplayStore(tmp_path / "replay")
    for ep in range(6):
        _add_contiguous_episode(
            store,
            env_id="toy",
            run_id="r0",
            episode_id=ep,
            length=6,
            base_val=ep * 20,
            terminated_last=(ep % 2 == 0),
            truncated_last=(ep % 2 == 1),
            height=8,
            width=8,
        )

    train_keys, val_keys = store.train_val_episode_key_split(val_fraction=0.33, seed=0)
    train_sampler = ReplaySequenceSampler(store, context_length=2, horizon=3, episode_keys=train_keys)
    val_sampler = ReplaySequenceSampler(store, context_length=2, horizon=3, episode_keys=val_keys)

    torch.manual_seed(42)
    model = _DummyWorldModel(num_actions=4, latent_dim=8)
    optimizer = torch.optim.AdamW(model.online_parameters(), lr=1e-3)
    cfg = TrainerConfig(
        huber_delta=1.0,
        one_step_weight=0.5,
        lambda_var=0.05,
        lambda_cov=0.01,
        ema_decay=0.95,
        grad_clip_norm=1.0,
    )
    out_dir = tmp_path / "run_out"
    trainer = M2Trainer(model, optimizer=optimizer, config=cfg, output_dir=out_dir)

    # Single step check
    batch = train_sampler.sample_batch(4, np.random.default_rng(0))
    step_metrics = trainer.train_step(batch)
    assert step_metrics["step"] == 1.0
    assert math.isfinite(step_metrics["loss"])
    assert step_metrics["ema_param_dist"] > 0.0
    assert "loss_h1" in step_metrics and "loss_h3" in step_metrics
    assert "effective_rank" in step_metrics

    # Invalid batch rejection (out-of-range action)
    bad_actions = batch.rollout_actions.clone()
    bad_actions[0, 0] = 99
    bad_batch = M2SequenceBatch(
        context_obs=batch.context_obs,
        context_actions=batch.context_actions,
        context_mask=batch.context_mask,
        rollout_actions=bad_actions,
        target_obs=batch.target_obs,
        valid_mask=batch.valid_mask,
        terminated=batch.terminated,
        truncated=batch.truncated,
        episode_keys=batch.episode_keys,
        step_ids=batch.step_ids,
    )
    with pytest.raises(InvalidBatchError):
        trainer.train_step(bad_batch)

    # Evaluate invariance: params, EMA target, and optimizer state must be unchanged
    pre_state = {k: v.clone() for k, v in model.state_dict().items()}
    val_metrics_a = trainer.evaluate(val_sampler, batch_size=4, eval_seed=123, shuffle_actions=False)
    val_metrics_b = trainer.evaluate(val_sampler, batch_size=4, eval_seed=123, shuffle_actions=False)
    val_metrics_shuf = trainer.evaluate(val_sampler, batch_size=4, eval_seed=123, shuffle_actions=True)

    assert val_metrics_a == val_metrics_b
    assert val_metrics_a["num_valid_windows"] == float(len(val_sampler))
    assert "val_loss_h1" in val_metrics_a and "val_loss_h3" in val_metrics_a
    assert val_metrics_a["val_loss"] != val_metrics_shuf["val_loss"]
    for k, v in model.state_dict().items():
        assert torch.equal(v, pre_state[k])

    # Full train() loop + JSONL metrics + checkpoint + resume
    history = trainer.train(
        train_sampler,
        val_sampler,
        num_steps=4,
        batch_size=4,
        val_every=2,
        checkpoint_every=3,
        seed=42,
        config_dict={"seed": 42},
        split_metadata={"train": [list(k) for k in train_keys], "val": [list(k) for k in val_keys]},
    )
    # Started at step=1 -> ran steps 2, 3, 4 => 3 history entries
    assert [int(r["step"]) for r in history] == [2, 3, 4]
    assert "val_loss" in history[0]  # step 2
    assert "val_loss" in history[2]  # final step 4

    metrics_file = out_dir / "metrics.jsonl"
    assert metrics_file.exists()
    lines = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3

    ckpt_step3 = out_dir / "checkpoints" / "step_000003.pt"
    ckpt_step4 = out_dir / "checkpoints" / "step_000004.pt"
    assert ckpt_step3.exists() and ckpt_step4.exists()

    # Resume from step 3 -> runs step 4 and step 5 cleanly
    model_resumed = _DummyWorldModel(num_actions=4, latent_dim=8)
    opt_resumed = torch.optim.AdamW(model_resumed.online_parameters(), lr=1e-3)
    trainer_resumed = M2Trainer(model_resumed, optimizer=opt_resumed, config=cfg)
    resumed_hist = trainer_resumed.train(
        train_sampler,
        val_sampler,
        num_steps=5,
        batch_size=4,
        val_every=5,
        checkpoint_every=0,
        seed=42,
        config_dict={"seed": 42},
        split_metadata={},
        resume_from=ckpt_step3,
    )
    assert [int(r["step"]) for r in resumed_hist] == [4, 5]


    # Resume parity: uninterrupted 4-step run vs resumed from step 2 must match identically
    torch.manual_seed(123)
    m_full = _DummyWorldModel(num_actions=4, latent_dim=8)
    opt_full = torch.optim.AdamW(m_full.online_parameters(), lr=1e-3)
    tr_full = M2Trainer(m_full, optimizer=opt_full, config=cfg, output_dir=tmp_path / "full_run")
    full_hist = tr_full.train(
        train_sampler,
        val_sampler,
        num_steps=4,
        batch_size=4,
        val_every=2,
        checkpoint_every=2,
        seed=42,
        config_dict={"seed": 42},
        split_metadata={},
    )

    torch.manual_seed(999)  # intentionally different initial weights before loading ckpt
    m_res = _DummyWorldModel(num_actions=4, latent_dim=8)
    opt_res = torch.optim.AdamW(m_res.online_parameters(), lr=1e-3)
    tr_res = M2Trainer(m_res, optimizer=opt_res, config=cfg, output_dir=tmp_path / "resumed_run")
    res_hist = tr_res.train(
        train_sampler,
        val_sampler,
        num_steps=4,
        batch_size=4,
        val_every=2,
        checkpoint_every=2,
        seed=42,
        config_dict={"seed": 42},
        split_metadata={},
        resume_from=tmp_path / "full_run" / "checkpoints" / "step_000002.pt",
    )

    assert [int(r["step"]) for r in res_hist] == [3, 4]
    for r_full, r_res in zip(full_hist[2:], res_hist, strict=True):
        assert r_res["loss"] == pytest.approx(r_full["loss"], rel=0.0, abs=1e-7)
        assert r_res["pred_loss"] == pytest.approx(r_full["pred_loss"], rel=0.0, abs=1e-7)
        assert r_res["ema_param_dist"] == pytest.approx(r_full["ema_param_dist"], rel=0.0, abs=1e-7)
    for k, v in m_full.state_dict().items():
        assert torch.equal(v, m_res.state_dict()[k])


def test_trainer_with_real_world_model_and_k1_and_k3(tmp_path: Path) -> None:
    from acwl.models import WorldModel

    store = EpisodeReplayStore(tmp_path / "replay_real")
    for ep in range(4):
        _add_contiguous_episode(
            store,
            env_id="toy",
            run_id="r0",
            episode_id=ep,
            length=5,
            base_val=ep * 15,
            terminated_last=True,
            height=40,
            width=40,
        )

    train_keys, val_keys = store.train_val_episode_key_split(val_fraction=0.25, seed=0)
    for ctx_len in (1, 3):
        train_sampler = ReplaySequenceSampler(
            store, context_length=ctx_len, horizon=2, episode_keys=train_keys
        )
        val_sampler = ReplaySequenceSampler(
            store, context_length=ctx_len, horizon=2, episode_keys=val_keys
        )
        wm = WorldModel(
            num_actions=4,
            channels=(8, 16, 16, 16),
            latent_dim=16,
            predictor_hidden_dim=16,
            action_embed_dim=8,
            num_heads=2,
        )
        opt = torch.optim.AdamW(wm.online_parameters(), lr=1e-3)
        trainer = M2Trainer(
            wm,
            optimizer=opt,
            config=TrainerConfig(ema_decay=0.95),
            output_dir=tmp_path / f"out_k{ctx_len}",
        )
        hist = trainer.train(
            train_sampler,
            val_sampler,
            num_steps=2,
            batch_size=2,
            val_every=2,
            checkpoint_every=2,
            seed=7,
            config_dict={"context_length": ctx_len},
            split_metadata={"train": [list(k) for k in train_keys]},
        )
        assert len(hist) == 2
        assert math.isfinite(hist[-1]["loss"])
        assert math.isfinite(hist[-1]["val_loss"])
        wm.assert_target_isolated()
