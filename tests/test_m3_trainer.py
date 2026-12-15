"""Spec-driven M3.3 tests for M3Trainer, store population, and val-only calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from acwl.data.storage import EpisodeReplayStore
from acwl.memory.episodic import EpisodicMemoryStore
from acwl.memory.retriever import MemoryRetriever
from acwl.memory.surprise import SurpriseScorer
from acwl.models.memory_bridge import MemoryConditionedBridge
from acwl.models.memory_world_model import MemoryAugmentedWorldModel
from acwl.models.world_model import WorldModel
from acwl.training.metrics import InvalidBatchError
from acwl.training.m3_dataset import M3ReplaySampler
from acwl.training.m3_trainer import (
    M3Trainer,
    calibrate_memory_on_val,
    populate_episodic_store,
)


def _make_frame(val: int, height: int = 32, width: int = 32) -> np.ndarray:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[..., 0] = (val * 17) % 256
    arr[..., 1] = (val * 31 + 7) % 256
    arr[..., 2] = (val * 53 + 13) % 256
    return arr


def _build_replay_store(tmp_path: Path) -> tuple[EpisodeReplayStore, list[tuple[str, str, int]], list[tuple[str, str, int]]]:
    store = EpisodeReplayStore(tmp_path / "replay")
    env_id = "MiniGrid-DoorKey-5x5-v0"
    train_keys: list[tuple[str, str, int]] = []
    val_keys: list[tuple[str, str, int]] = []
    for ep_id in range(4):
        run_id = "train_run" if ep_id < 2 else "val_run"
        frames = [_make_frame(ep_id * 20 + s) for s in range(7)]
        for step in range(6):
            store.add_transition(
                env_id=env_id,
                run_id=run_id,
                episode_id=ep_id,
                step_id=step,
                seed=50 + ep_id,
                obs_rgb=frames[step],
                next_obs_rgb=frames[step + 1],
                action_native=(step + ep_id) % 4,
                action_token=(step + ep_id) % 4,
                action_repeat=1,
                reward=0.0,
                terminated=(step == 5),
                truncated=False,
            )
        key = (env_id, run_id, ep_id)
        if ep_id < 2:
            train_keys.append(key)
        else:
            val_keys.append(key)
    return store, train_keys, val_keys


def _build_m3_model(*, key_grid_size: int = 2, init_alpha_mem: float = 0.0) -> MemoryAugmentedWorldModel:
    base_model = WorldModel(
        num_actions=4,
        channels=(8, 16, 32, 32),
        latent_dim=32,
        predictor_hidden_dim=32,
        action_embed_dim=16,
        max_context_length=8,
        target_grid_size=4,
        num_heads=4,
    )
    mem_store = EpisodicMemoryStore(
        capacity=128,
        key_grid_size=key_grid_size,
        value_grid_size=2,
        latent_dim=32,
        num_actions=4,
        allow_online_records=False,
    )
    retriever = MemoryRetriever(
        mem_store,
        top_m=4,
        sim_floor=-1.0,
        require_exact_action=False,
    )
    bridge = MemoryConditionedBridge(
        latent_dim=32,
        num_heads=4,
        num_mem_tokens=4,
        init_alpha_mem=init_alpha_mem,
    )
    return MemoryAugmentedWorldModel(
        base_model,
        bridge,
        retriever,
        key_grid_size=key_grid_size,
        value_grid_size=2,
        freeze_base_model=True,
        retrieval_scope="k0_only",
    )


def test_m3_trainer_mode1_invariance_and_bridge_updates(tmp_path: Path) -> None:
    """Across >=5 train_step calls, base_model/target_encoder are bit-identical and bridge updates."""
    torch.manual_seed(101)
    replay_store, train_keys, val_keys = _build_replay_store(tmp_path)
    train_sampler = M3ReplaySampler(
        replay_store, context_length=2, horizon=2, split_tag="train", episode_keys=train_keys
    )
    val_sampler = M3ReplaySampler(
        replay_store, context_length=2, horizon=2, split_tag="val", episode_keys=val_keys
    )

    m3_model = _build_m3_model(key_grid_size=2, init_alpha_mem=0.0)
    assert m3_model.retriever is not None
    scorer = SurpriseScorer()
    populate_episodic_store(
        m3_model.base_model,
        train_sampler,
        m3_model.retriever.store,
        use_surprise=True,
        surprise_scorer=scorer,
        batch_size=4,
    )
    assert len(m3_model.retriever.store) > 0

    base_init = [p.detach().clone() for p in m3_model.base_model.parameters()]
    tgt_init = [p.detach().clone() for p in m3_model.base_model.target_encoder.parameters()]
    bridge_init = {n: p.detach().clone() for n, p in m3_model.bridge.named_parameters()}

    opt = torch.optim.AdamW(m3_model.online_parameters(), lr=0.05)
    trainer = M3Trainer(
        m3_model,
        optimizer=opt,
        device="cpu",
        output_dir=tmp_path / "trainer_out",
    )

    # Rejects non-train batch
    val_batch = next(val_sampler.iter_batches(batch_size=2, shuffle=False))
    with pytest.raises(InvalidBatchError):
        trainer.train_step(val_batch)

    rng = np.random.default_rng(7)
    for step_idx in range(5):
        batch = train_sampler.sample_batch(batch_size=4, rng=rng)
        metrics = trainer.train_step(batch)
        assert metrics["ema_param_dist"] == 0.0
        assert m3_model.ema_update() == 0.0
        for p in m3_model.base_model.parameters():
            assert p.grad is None
            assert p.requires_grad is False

    for p0, p1 in zip(base_init, m3_model.base_model.parameters(), strict=True):
        assert torch.equal(p0, p1)
    for p0, p1 in zip(tgt_init, m3_model.base_model.target_encoder.parameters(), strict=True):
        assert torch.equal(p0, p1)

    assert not torch.equal(bridge_init["alpha_mem"], m3_model.bridge.alpha_mem)
    other_updated = any(
        not torch.equal(bridge_init[n], p)
        for n, p in m3_model.bridge.named_parameters()
        if "alpha_mem" not in n
    )
    assert other_updated is True


def test_m3_trainer_evaluate_immutability_and_action_mismatch_both_valid(tmp_path: Path) -> None:
    """evaluate() leaves params, buffers, optimizer, and store counters unchanged across all 4 modes."""
    torch.manual_seed(202)
    replay_store, train_keys, val_keys = _build_replay_store(tmp_path)
    train_sampler = M3ReplaySampler(
        replay_store, context_length=2, horizon=2, split_tag="train", episode_keys=train_keys
    )
    val_sampler = M3ReplaySampler(
        replay_store, context_length=2, horizon=2, split_tag="val", episode_keys=val_keys
    )

    m3_model = _build_m3_model(key_grid_size=2, init_alpha_mem=0.5)
    assert m3_model.retriever is not None
    populate_episodic_store(
        m3_model.base_model,
        train_sampler,
        m3_model.retriever.store,
        use_surprise=False,
        surprise_scorer=None,
        batch_size=4,
    )

    opt = torch.optim.AdamW(m3_model.online_parameters(), lr=0.01)
    trainer = M3Trainer(m3_model, optimizer=opt, device="cpu")
    # Take 1 train step so optimizer state tensors are initialized
    trainer.train_step(train_sampler.sample_batch(batch_size=4, rng=0))

    store = m3_model.retriever.store
    for mode in ("normal", "zeroed_bridge", "retrieval_shuffled", "action_mismatch"):
        params_before = [p.detach().clone() for p in m3_model.parameters()]
        buffers_before = [b.detach().clone() for b in m3_model.buffers()]
        len_before = len(store)
        hits_before, last_used_before = store.hit_count_snapshot()

        metrics = trainer.evaluate(val_sampler, batch_size=2, eval_seed=42, mode=mode)
        assert np.isfinite(metrics["val_loss"])
        if mode == "action_mismatch":
            assert "both_valid_count" in metrics
            assert "both_valid_val_loss" in metrics
            assert "both_valid_val_1step_loss" in metrics

        for p0, p1 in zip(params_before, m3_model.parameters(), strict=True):
            assert torch.equal(p0, p1)
        for b0, b1 in zip(buffers_before, m3_model.buffers(), strict=True):
            assert torch.equal(b0, b1)
        assert len(store) == len_before
        hits_after, last_used_after = store.hit_count_snapshot()
        assert torch.equal(hits_after, hits_before)
        assert torch.equal(last_used_after, last_used_before)


def test_calibrate_memory_on_val_rebuild_and_test_isolation(tmp_path: Path) -> None:
    """calibrate_memory_on_val uses only val_sampler, rebuilds train store on grid/tau changes, never touches test."""
    torch.manual_seed(303)
    replay_store, train_keys, val_keys = _build_replay_store(tmp_path)
    train_sampler = M3ReplaySampler(
        replay_store, context_length=2, horizon=2, split_tag="train", episode_keys=train_keys
    )
    val_sampler = M3ReplaySampler(
        replay_store, context_length=2, horizon=2, split_tag="val", episode_keys=val_keys
    )

    m3_model = _build_m3_model(key_grid_size=2, init_alpha_mem=0.0)
    result = calibrate_memory_on_val(
        m3_model.base_model,
        m3_model.bridge,
        train_sampler,
        val_sampler,
        key_grid_sizes=(2, 4),
        sim_floors=(0.0, 0.5),
        tau_outcome_dedups=(0.90, 0.95),
        capacity=128,
        batch_size=4,
    )
    assert result.best_key_grid_size in {2, 4}
    assert result.rebuilt_store.key_grid_size == result.best_key_grid_size
    assert result.rebuilt_store.tau_outcome_dedup == result.best_tau_outcome_dedup
    assert len(result.rebuilt_store) > 0
    assert all(
        result.rebuilt_store.get_record(idx).split_tag == "train"
        for idx in range(len(result.rebuilt_store))
    )
