"""MPS float64 compatibility, CPU numerical invariance, and end-to-end device tests."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from acwl.data.storage import EpisodeReplayStore
from acwl.models.world_model import WorldModel, _accum_dtype as world_model_accum_dtype
from acwl.training.checkpoint import load_checkpoint, save_checkpoint
from acwl.training.dataset import ReplaySequenceSampler
from acwl.training.ema import (
    _accum_dtype as ema_accum_dtype,
    ema_parameter_distance,
    sync_target_network,
    update_ema,
)
from acwl.training.losses import compute_world_model_loss
from acwl.training.metrics import (
    _accum_dtype as metrics_accum_dtype,
    check_finite_loss_and_grads,
    compute_latent_diagnostics,
)
from acwl.training.trainer import M2Trainer, TrainerConfig


def _populate_replay_store(
    store_dir: Path,
    *,
    num_episodes: int = 4,
    ep_length: int = 8,
    height: int = 32,
    width: int = 32,
    num_actions: int = 5,
) -> EpisodeReplayStore:
    store = EpisodeReplayStore(store_dir)
    rng = np.random.default_rng(123)
    for ep in range(num_episodes):
        frames = [
            rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
            for _ in range(ep_length + 1)
        ]
        for step in range(ep_length):
            store.add_transition(
                env_id="MiniGrid-DoorKey-5x5-v0",
                run_id="mps_test",
                episode_id=ep,
                step_id=step,
                seed=100 + ep,
                obs_rgb=frames[step],
                next_obs_rgb=frames[step + 1],
                action_native=(step + ep) % num_actions,
                action_token=(step + ep) % num_actions,
                action_repeat=1,
                reward=0.0,
                terminated=(step == ep_length - 1),
                truncated=False,
            )
    return store


def test_accum_dtype_helper_across_devices() -> None:
    """_accum_dtype uses float32 only on MPS and preserves float64 on CPU/CUDA."""
    for fn in (metrics_accum_dtype, ema_accum_dtype, world_model_accum_dtype):
        assert fn(torch.device("cpu")) == torch.float64
        assert fn(torch.device("cuda", 0)) == torch.float64
        assert fn(torch.device("mps")) == torch.float32
        assert fn(torch.device("mps", 0)) == torch.float32
        assert fn("cpu") == torch.float64
        assert fn("mps") == torch.float32


def test_cpu_numerical_invariance_float64_accumulation() -> None:
    """CPU grad norm, ema_parameter_distance, and WorldModel.ema_update match exact float64 math."""
    torch.manual_seed(7)

    # 1. check_finite_loss_and_grads bit-for-bit float64 invariance
    mod = nn.Sequential(nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 3))
    x = torch.randn(4, 6)
    loss = mod(x).pow(2).sum()
    loss.backward()

    expected_sq_grad = 0.0
    for p in mod.parameters():
        assert p.grad is not None
        g64 = p.grad.detach().to(dtype=torch.float64)
        expected_sq_grad += float(torch.sum(g64 * g64).item())
    expected_grad_norm = math.sqrt(expected_sq_grad)

    observed_grad_norm = check_finite_loss_and_grads(loss, mod)
    assert observed_grad_norm == expected_grad_norm

    # 2. ema_parameter_distance & update_ema bit-for-bit float64 invariance
    online = copy.deepcopy(mod)
    target = copy.deepcopy(mod)
    with torch.no_grad():
        for p in target.parameters():
            p.add_(0.125)

    expected_sq_ema = 0.0
    with torch.no_grad():
        for p_on, p_tgt in zip(online.parameters(), target.parameters(), strict=True):
            diff64 = p_on.detach().to(dtype=torch.float64) - p_tgt.detach().to(dtype=torch.float64)
            expected_sq_ema += float(torch.sum(diff64 * diff64).item())
    expected_ema_dist = math.sqrt(expected_sq_ema)

    assert ema_parameter_distance(online, target) == expected_ema_dist

    # 3. WorldModel.ema_update bit-for-bit float64 invariance
    wm = WorldModel(
        num_actions=5,
        channels=(8, 16, 16, 16),
        latent_dim=16,
        predictor_hidden_dim=16,
        action_embed_dim=8,
    )
    with torch.no_grad():
        for p in wm.online_encoder.parameters():
            p.add_(0.05)

    tau = 0.99
    wm_ref = copy.deepcopy(wm)
    with torch.no_grad():
        for p_on, p_tgt in zip(
            wm_ref.online_encoder.parameters(),
            wm_ref.target_encoder.parameters(),
            strict=True,
        ):
            p_tgt.data.mul_(tau).add_(p_on.data, alpha=1.0 - tau)
        ref_sq = torch.zeros((), dtype=torch.float64)
        for p_on, p_tgt in zip(
            wm_ref.online_encoder.parameters(),
            wm_ref.target_encoder.parameters(),
            strict=True,
        ):
            diff64 = (p_on.detach() - p_tgt.detach()).to(dtype=torch.float64)
            ref_sq = ref_sq + torch.sum(diff64 * diff64)
        expected_wm_dist = float(torch.sqrt(ref_sq).item())

    observed_wm_dist = wm.ema_update(tau)
    assert observed_wm_dist == expected_wm_dist


def test_simulated_mps_float32_fallback_avoids_float64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate MPS _accum_dtype fallback on any host and verify zero float64 allocations."""
    import acwl.models.world_model as wm_mod
    import acwl.training.ema as ema_mod
    import acwl.training.metrics as metrics_mod

    seen_dtypes: list[torch.dtype] = []
    orig_to = torch.Tensor.to

    def spy_to(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        dtype_arg = kwargs.get("dtype")
        if dtype_arg is None and len(args) == 1 and isinstance(args[0], torch.dtype):
            dtype_arg = args[0]
        if dtype_arg is not None:
            seen_dtypes.append(dtype_arg)
            if dtype_arg == torch.float64:
                raise TypeError("Simulated MPS float64 rejection")
        return orig_to(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(metrics_mod, "_accum_dtype", lambda _dev: torch.float32)
    monkeypatch.setattr(ema_mod, "_accum_dtype", lambda _dev: torch.float32)
    monkeypatch.setattr(wm_mod, "_accum_dtype", lambda _dev: torch.float32)
    monkeypatch.setattr(torch.Tensor, "to", spy_to)

    torch.manual_seed(11)
    wm = WorldModel(
        num_actions=4,
        channels=(8, 16, 16, 16),
        latent_dim=16,
        predictor_hidden_dim=16,
        action_embed_dim=8,
    )
    obs = torch.randint(0, 255, (2, 2, 16, 16, 3), dtype=torch.uint8)
    tgt = torch.randint(0, 255, (2, 2, 16, 16, 3), dtype=torch.uint8)
    r_act = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
    c_act = torch.tensor([[1], [0]], dtype=torch.int64)
    c_mask = torch.ones((2, 2), dtype=torch.bool)
    a_mask = torch.ones((2, 2), dtype=torch.bool)

    out = wm(
        obs,
        r_act,
        target_obs_hwc=tgt,
        context_actions=c_act,
        context_mask=c_mask,
        action_mask=a_mask,
    )
    loss_res = compute_world_model_loss(out.z_context, out.pred_latents, out.target_latents, a_mask)
    loss_res.total.backward()

    grad_norm = check_finite_loss_and_grads(loss_res.total, wm)
    ema_dist_wm = wm.ema_update(0.95)
    ema_dist_fn = update_ema(wm.online_encoder, wm.target_encoder, 0.95)

    assert math.isfinite(grad_norm) and grad_norm > 0.0
    assert math.isfinite(ema_dist_wm) and ema_dist_wm >= 0.0
    assert math.isfinite(ema_dist_fn) and ema_dist_fn >= 0.0
    assert torch.float64 not in seen_dtypes
    assert torch.float32 in seen_dtypes


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS backend not available")
def test_mps_world_model_ema_metrics_end_to_end() -> None:
    """Run WorldModel forward/backward/ema_update and EMA/metrics helpers directly on MPS."""
    device = torch.device("mps")
    torch.manual_seed(21)

    wm = WorldModel(
        num_actions=5,
        channels=(8, 16, 16, 16),
        latent_dim=16,
        predictor_hidden_dim=16,
        action_embed_dim=8,
    ).to(device)

    obs = torch.randint(0, 255, (3, 3, 32, 32, 3), dtype=torch.uint8, device=device)
    tgt = torch.randint(0, 255, (3, 4, 32, 32, 3), dtype=torch.uint8, device=device)
    r_act = torch.randint(0, 5, (3, 4), dtype=torch.int64, device=device)
    c_act = torch.randint(0, 5, (3, 2), dtype=torch.int64, device=device)
    c_mask = torch.ones((3, 3), dtype=torch.bool, device=device)
    a_mask = torch.ones((3, 4), dtype=torch.bool, device=device)

    out = wm(
        obs,
        r_act,
        target_obs_hwc=tgt,
        context_actions=c_act,
        context_mask=c_mask,
        action_mask=a_mask,
    )
    assert out.z_context.device.type == "mps"
    assert out.pred_latents.device.type == "mps"
    assert out.target_latents is not None and out.target_latents.device.type == "mps"

    loss_res = compute_world_model_loss(out.z_context, out.pred_latents, out.target_latents, a_mask)
    loss_res.total.backward()

    grad_norm = check_finite_loss_and_grads(loss_res.total, wm)
    assert math.isfinite(grad_norm) and grad_norm > 0.0

    # Force a parameter difference so EMA update produces a strictly positive distance.
    with torch.no_grad():
        for p in wm.online_encoder.parameters():
            p.add_(0.01)

    wm_dist = wm.ema_update(0.9)
    assert math.isfinite(wm_dist) and wm_dist > 0.0
    wm.assert_target_isolated()

    fn_dist = update_ema(wm.online_encoder, wm.target_encoder, 0.9)
    assert math.isfinite(fn_dist) and fn_dist > 0.0
    assert ema_parameter_distance(wm.online_encoder, wm.target_encoder) == pytest.approx(
        fn_dist, rel=1e-6
    )

    sync_target_network(wm.online_encoder, wm.target_encoder)
    assert ema_parameter_distance(wm.online_encoder, wm.target_encoder) == pytest.approx(0.0)

    diag = compute_latent_diagnostics(out.z_context, out.pred_latents, out.target_latents, a_mask)
    assert all(math.isfinite(v) for v in diag.values())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS backend not available")
def test_mps_trainer_evaluate_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Verify ReplaySequenceSampler, M2Trainer train_step/evaluate/train, and checkpoints on MPS."""
    store = _populate_replay_store(tmp_path / "store", num_episodes=4, ep_length=8)
    train_keys, val_keys = store.train_val_episode_key_split(val_fraction=0.25, seed=42)
    train_sampler = ReplaySequenceSampler(
        store, context_length=3, horizon=3, episode_keys=train_keys
    )
    val_sampler = ReplaySequenceSampler(
        store, context_length=3, horizon=3, episode_keys=val_keys
    )

    torch.manual_seed(99)
    wm = WorldModel(
        num_actions=5,
        channels=(8, 16, 16, 16),
        latent_dim=16,
        predictor_hidden_dim=16,
        action_embed_dim=8,
    )
    opt = torch.optim.AdamW(wm.online_parameters(), lr=3e-4, weight_decay=1e-4)
    out_dir = tmp_path / "mps_run"
    trainer = M2Trainer(
        wm,
        optimizer=opt,
        config=TrainerConfig(device="mps", ema_decay=0.99),
        output_dir=out_dir,
    )
    assert trainer.device.type == "mps"
    assert next(trainer.world_model.parameters()).device.type == "mps"

    batch = train_sampler.sample_batch(4, rng=0)
    step_metrics = trainer.train_step(batch)
    assert step_metrics["step"] == 1.0
    assert math.isfinite(step_metrics["loss"])
    assert math.isfinite(step_metrics["grad_norm"]) and step_metrics["grad_norm"] > 0.0
    assert math.isfinite(step_metrics["ema_param_dist"])

    history = trainer.train(
        train_sampler,
        val_sampler,
        num_steps=3,
        batch_size=4,
        val_every=3,
        checkpoint_every=3,
        seed=42,
        config_dict={"device": "mps"},
        split_metadata={"train": len(train_keys), "val": len(val_keys)},
    )
    assert len(history) == 2
    assert math.isfinite(history[-1]["val_loss"])

    eval_normal = trainer.evaluate(val_sampler, batch_size=4, eval_seed=7, shuffle_actions=False)
    eval_shuffled = trainer.evaluate(val_sampler, batch_size=4, eval_seed=7, shuffle_actions=True)
    assert math.isfinite(eval_normal["val_loss"])
    assert math.isfinite(eval_shuffled["val_loss"])

    # Checkpoint save -> reload onto MPS and onto CPU must reproduce val_loss.
    ckpt_path = out_dir / "checkpoints" / "step_000003.pt"
    assert ckpt_path.exists()

    extra_ckpt = save_checkpoint(
        tmp_path / "manual_mps.pt",
        world_model=trainer.world_model,
        optimizer=trainer.optimizer,
        step=trainer.step,
        config={"device": "mps"},
        split_metadata={"train": len(train_keys), "val": len(val_keys)},
    )

    wm_mps = WorldModel(
        num_actions=5,
        channels=(8, 16, 16, 16),
        latent_dim=16,
        predictor_hidden_dim=16,
        action_embed_dim=8,
    ).to("mps")
    opt_mps = torch.optim.AdamW(wm_mps.online_parameters(), lr=3e-4, weight_decay=1e-4)
    meta_mps = load_checkpoint(
        extra_ckpt, world_model=wm_mps, optimizer=opt_mps, map_location="mps"
    )
    assert meta_mps["step"] == 3
    eval_mps_reloaded = M2Trainer(
        wm_mps, optimizer=opt_mps, config=TrainerConfig(device="mps")
    ).evaluate(val_sampler, batch_size=4, eval_seed=7, shuffle_actions=False)
    assert eval_mps_reloaded["val_loss"] == pytest.approx(eval_normal["val_loss"], rel=1e-6, abs=1e-6)

    wm_cpu = WorldModel(
        num_actions=5,
        channels=(8, 16, 16, 16),
        latent_dim=16,
        predictor_hidden_dim=16,
        action_embed_dim=8,
    )
    opt_cpu = torch.optim.AdamW(wm_cpu.online_parameters(), lr=3e-4, weight_decay=1e-4)
    meta_cpu = load_checkpoint(
        ckpt_path, world_model=wm_cpu, optimizer=opt_cpu, map_location="cpu"
    )
    assert meta_cpu["step"] == 3
    eval_cpu_reloaded = M2Trainer(
        wm_cpu, optimizer=opt_cpu, config=TrainerConfig(device="cpu")
    ).evaluate(val_sampler, batch_size=4, eval_seed=7, shuffle_actions=False)
    assert eval_cpu_reloaded["val_loss"] == pytest.approx(eval_normal["val_loss"], rel=1e-4, abs=1e-5)
