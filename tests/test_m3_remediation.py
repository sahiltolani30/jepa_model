"""Comprehensive regression tests for M3 Phase A remediation (R1-R10)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from acwl.config import M2LossConfig, M2ModelConfig, M2TrainingConfig, EnvConfig, M3ExperimentConfig, M3MemoryConfig
from acwl.contracts.types import ActionSpaceSpec
from acwl.data.storage import EpisodeKey, EpisodeReplayStore
from acwl.memory.episodic import EpisodicMemoryStore
from acwl.memory.retriever import MemoryQueryMetadata, MemoryRetriever
from acwl.models.memory_bridge import MemoryConditionedBridge
from acwl.models.memory_world_model import MemoryAugmentedWorldModel
from acwl.models.world_model import WorldModel
from acwl.training.m3_dataset import M3ReplaySampler
from acwl.training.m3_experiment import (
    _split_three_way_counterfactual,
    run_m3_experiment,
)
from acwl.training.m3_trainer import (
    calibrate_memory_on_val,
    evaluate_counterfactual_ranking,
    evaluate_static_toggle_h1,
    populate_episodic_store,
)


def _unit_key(dim: int, idx: int = 0) -> torch.Tensor:
    vec = torch.zeros((dim,), dtype=torch.float32)
    vec[idx % dim] = 1.0
    return vec


def _delta(n_tokens: int, dim: int, val: float = 0.0) -> torch.Tensor:
    t = torch.zeros((n_tokens, dim), dtype=torch.float32)
    if val != 0.0:
        t[0, 0] = val
    return t


def _meta(
    *,
    env_id: str = "E",
    split_tag: str = "train",
    episode_key: EpisodeKey = ("E", "r0", 99),
    anchor_step: int = 0,
    starting_state_id: str | None = None,
    query_frame_id: str = "fq",
    target_frame_id: str = "ft",
    exclude_exact_clones: bool = True,
) -> MemoryQueryMetadata:
    return MemoryQueryMetadata(
        env_ids=(env_id,),
        split_tag=split_tag,  # type: ignore[arg-type]
        episode_keys=(episode_key,),
        anchor_steps=torch.tensor([anchor_step], dtype=torch.int64),
        starting_state_ids=(starting_state_id,),
        query_frame_ids=(query_frame_id,),
        target_frame_ids=(target_frame_id,),
        exclude_exact_clones=exclude_exact_clones,
    )


# ---------------------------------------------------------------------------
# R1: Bounded merge provenance & multi-source retrieval isolation
# ---------------------------------------------------------------------------


def test_r1_merge_provenance_isolation_capacity_eviction_online_and_persistence(
    tmp_path: Path,
) -> None:
    D = 8
    k0 = _unit_key(4 * D, 0)
    d_zero = _delta(4, D, 0.0)
    store = EpisodicMemoryStore(
        capacity=4,
        latent_dim=D,
        key_grid_size=2,
        value_grid_size=2,
        num_actions=4,
        allowed_splits=("train", "online"),
        allow_online_records=True,
        max_sources_per_record=2,
        tau_dedup=0.95,
        tau_outcome_dedup=0.95,
        tau_insert=0.0,
    )

    # Canonical record: ep0, step 0, starting_state s_orig, frames (f0, fn0)
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 0),
            step_id=0,
            starting_state_id="s_orig",
            obs_frame_id="f0",
            next_obs_frame_id="fn0",
            state_key=k0,
            action_token=1,
            action_repeat=1,
            outcome_delta_compact=d_zero,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.1,
            encoder_step=0,
        )
        == "inserted"
    )
    # Merge source from same episode at step 5, sibling s_sib, exact clone frames (f_clone, fn_clone)
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 0),
            step_id=5,
            starting_state_id="s_sib",
            obs_frame_id="f_clone",
            next_obs_frame_id="fn_clone",
            state_key=k0,
            action_token=1,
            action_repeat=1,
            outcome_delta_compact=d_zero,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.2,
            surprise=1.2,
            salience=0.2,
            encoder_step=0,
        )
        == "merged"
    )
    assert len(store) == 1

    # Resubmitting the merged source identity MUST be rejected
    with pytest.raises(ValueError, match="already exists"):
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 0),
            step_id=5,
            starting_state_id="s_other",
            obs_frame_id="fx",
            next_obs_frame_id="fy",
            state_key=k0,
            action_token=1,
            action_repeat=1,
            outcome_delta_compact=d_zero,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.1,
            encoder_step=0,
        )

    ret = MemoryRetriever(store, top_m=2, require_exact_action=True)
    # 1) Causal violation against merged source (step 5 >= anchor 3 in ep0)
    out_causal = ret.query_step(
        k0.unsqueeze(0),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        _meta(episode_key=("E", "r0", 0), anchor_step=3),
    )
    assert not bool(out_causal.valid_mask.any().item())

    # 2) Sibling violation against merged source s_sib
    out_sib = ret.query_step(
        k0.unsqueeze(0),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        _meta(starting_state_id="s_sib"),
    )
    assert not bool(out_sib.valid_mask.any().item())

    # 3) Exact-clone violation against merged source (f_clone, fn_clone)
    out_clone = ret.query_step(
        k0.unsqueeze(0),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        _meta(query_frame_id="f_clone", target_frame_id="fn_clone", exclude_exact_clones=True),
    )
    assert not bool(out_clone.valid_mask.any().item())

    # 4) Unrelated query succeeds
    out_ok = ret.query_step(
        k0.unsqueeze(0),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        _meta(episode_key=("E", "r0", 99), starting_state_id="s_fresh"),
    )
    assert bool(out_ok.valid_mask[0, 0].item())

    # 5) Provenance capacity (max_sources_per_record=2) reached -> 3rd matching transition stored separately
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 1),
            step_id=0,
            starting_state_id="s_third",
            obs_frame_id="f3",
            next_obs_frame_id="fn3",
            state_key=k0,
            action_token=1,
            action_repeat=1,
            outcome_delta_compact=d_zero,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.1,
            encoder_step=0,
        )
        == "inserted"
    )
    assert len(store) == 2

    # 6) Save/load preserves full multi-source provenance
    save_path = tmp_path / "store_r1.pt"
    store.save(save_path)
    loaded = EpisodicMemoryStore.load(save_path)
    assert loaded.get_record(0) == store.get_record(0)
    ret_loaded = MemoryRetriever(loaded, top_m=2, require_exact_action=True)
    # Slot 0 is blocked for s_sib, leaving only slot 1
    out_loaded_sib = ret_loaded.query_step(
        k0.unsqueeze(0),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        _meta(starting_state_id="s_sib"),
    )
    assert out_loaded_sib.retrieved_indices[0].tolist() == [1, -1]

    # 7) Online record cleanup preserves train merged sources and removes online sources
    assert (
        loaded.add(
            env_id="E",
            split_tag="online",
            episode_key=("E", "online", 0),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="fo0",
            next_obs_frame_id="fno0",
            state_key=_unit_key(4 * D, 1),
            action_token=2,
            action_repeat=1,
            outcome_delta_compact=d_zero,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.1,
            encoder_step=0,
        )
        == "inserted"
    )
    assert loaded.clear_online_records() == 1
    assert (("E", "online", 0), 0) not in loaded._seen_transitions
    assert (("E", "r0", 0), 5) in loaded._seen_transitions

    # 8) Eviction removes ALL contributing source identities of the victim slot
    ev_store = EpisodicMemoryStore(
        capacity=2,
        latent_dim=D,
        key_grid_size=2,
        value_grid_size=2,
        num_actions=4,
        diversity_fraction=0.0,
        max_sources_per_record=4,
    )
    ev_store.add(
        env_id="E",
        split_tag="train",
        episode_key=("E", "r0", 0),
        step_id=0,
        starting_state_id=None,
        obs_frame_id="a0",
        next_obs_frame_id="a1",
        state_key=k0,
        action_token=0,
        action_repeat=1,
        outcome_delta_compact=d_zero,
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=0.1,
        salience=0.1,
        encoder_step=0,
    )
    ev_store.add(
        env_id="E",
        split_tag="train",
        episode_key=("E", "r0", 0),
        step_id=2,
        starting_state_id=None,
        obs_frame_id="a2",
        next_obs_frame_id="a3",
        state_key=k0,
        action_token=0,
        action_repeat=1,
        outcome_delta_compact=d_zero,
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=0.1,
        salience=0.1,
        encoder_step=0,
    )
    ev_store.add(
        env_id="E",
        split_tag="train",
        episode_key=("E", "r0", 1),
        step_id=0,
        starting_state_id=None,
        obs_frame_id="b0",
        next_obs_frame_id="b1",
        state_key=_unit_key(4 * D, 1),
        action_token=1,
        action_repeat=1,
        outcome_delta_compact=d_zero,
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=5.0,
        salience=0.1,
        encoder_step=0,
    )
    # Force-insert a 3rd high-priority record -> evicts slot 0 (which held both step 0 and step 2 of ep0)
    ev_store.add(
        env_id="E",
        split_tag="train",
        episode_key=("E", "r0", 2),
        step_id=0,
        starting_state_id=None,
        obs_frame_id="c0",
        next_obs_frame_id="c1",
        state_key=_unit_key(4 * D, 2),
        action_token=2,
        action_repeat=1,
        outcome_delta_compact=d_zero,
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=9.0,
        salience=0.1,
        encoder_step=0,
        force_insert=True,
    )
    assert (("E", "r0", 0), 0) not in ev_store._seen_transitions
    assert (("E", "r0", 0), 2) not in ev_store._seen_transitions


# ---------------------------------------------------------------------------
# R4, R5, R6: force_insert, separate counters, global monotonic logical_clock
# ---------------------------------------------------------------------------


def test_r4_r5_r6_force_insert_counters_and_logical_clock(tmp_path: Path) -> None:
    D = 8
    k0 = _unit_key(4 * D, 0)
    d0 = _delta(4, D, 0.0)
    store = EpisodicMemoryStore(
        capacity=2,
        latent_dim=D,
        key_grid_size=2,
        value_grid_size=2,
        num_actions=4,
        diversity_fraction=0.0,
        tau_insert=10.0,
    )

    assert store.logical_clock == 0
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 0),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="f0",
            next_obs_frame_id="f1",
            state_key=k0,
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=d0,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.1,
            encoder_step=0,
        )
        == "inserted"
    )
    assert store.logical_clock == 1
    rec = store.get_record(0)
    assert rec.hit_count == 0
    assert rec.merge_count == 0
    assert rec.last_inserted_step == 1
    assert rec.last_merged_step == 0
    assert rec.last_retrieved_step == 0

    # Merge increments merge_count, NOT hit_count, and advances logical_clock even if step_id == 0
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 1),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="g0",
            next_obs_frame_id="g1",
            state_key=k0,
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=d0,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.1,
            encoder_step=0,
        )
        == "merged"
    )
    assert store.logical_clock == 2
    rec = store.get_record(0)
    assert rec.hit_count == 0
    assert rec.merge_count == 1
    assert rec.last_merged_step == 2
    assert rec.last_used_step == 2

    # force_insert=True skips merge & admission filter & full-capacity priority comparison,
    # while still rejecting exact duplicate source.
    with pytest.raises(ValueError, match="already exists"):
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 0),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="f0",
            next_obs_frame_id="f1",
            state_key=k0,
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=d0,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=0.0,
            salience=0.0,
            encoder_step=0,
            force_insert=True,
        )
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 2),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="h0",
            next_obs_frame_id="h1",
            state_key=k0,
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=d0,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=-5.0,  # below tau_insert=10.0
            salience=0.0,
            encoder_step=0,
            force_insert=True,
        )
        == "inserted"
    )
    assert len(store) == 2
    assert store.logical_clock == 3

    # Batch duplicate retrieval hit counts once per unique slot
    ret = MemoryRetriever(store, top_m=1, require_exact_action=True, w_rec=0.0)
    batch_meta = MemoryQueryMetadata(
        env_ids=("E", "E"),
        split_tag="train",
        episode_keys=(("E", "r0", 99), ("E", "r0", 98)),
        anchor_steps=torch.tensor([0, 0], dtype=torch.int64),
        starting_state_ids=(None, None),
        query_frame_ids=("q0", "q1"),
        target_frame_ids=("t0", "t1"),
        exclude_exact_clones=True,
    )
    ret.query_step(
        torch.stack([k0, k0], dim=0),
        torch.tensor([0, 0], dtype=torch.int64),
        torch.tensor([1, 1], dtype=torch.int64),
        None,
        batch_meta,
        record_hits=True,
    )
    assert store.logical_clock == 4
    rec0_after = store.get_record(0)
    assert rec0_after.hit_count == 1
    assert rec0_after.merge_count == 1
    assert rec0_after.last_retrieved_step == 4

    # Persistence preserves logical_clock
    p = tmp_path / "clock.pt"
    store.save(p)
    reloaded = EpisodicMemoryStore.load(p)
    assert reloaded.logical_clock == 4


# ---------------------------------------------------------------------------
# R7: Top-M ranking without min_valid - 1.0 sentinel
# ---------------------------------------------------------------------------


def test_r7_top_m_ranking_with_extreme_negative_valid_score() -> None:
    D = 8
    k0 = _unit_key(4 * D, 0)
    store = EpisodicMemoryStore(
        capacity=4,
        latent_dim=D,
        key_grid_size=2,
        value_grid_size=2,
        num_actions=2,
        diversity_fraction=0.0,
    )
    # Slot 0: valid action=0
    store.add(
        env_id="E",
        split_tag="train",
        episode_key=("E", "r0", 0),
        step_id=0,
        starting_state_id=None,
        obs_frame_id="f0",
        next_obs_frame_id="fn0",
        state_key=k0,
        action_token=0,
        action_repeat=1,
        outcome_delta_compact=_delta(4, D, 0.0),
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=-1e9,
        salience=0.1,
        encoder_step=0,
    )
    # Slot 1: invalid action=1
    store.add(
        env_id="E",
        split_tag="train",
        episode_key=("E", "r0", 1),
        step_id=0,
        starting_state_id=None,
        obs_frame_id="f1",
        next_obs_frame_id="fn1",
        state_key=k0,
        action_token=1,
        action_repeat=1,
        outcome_delta_compact=_delta(4, D, 0.0),
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=1.0,
        salience=0.1,
        encoder_step=0,
    )
    # Huge w_rec makes valid slot score hugely negative
    ret = MemoryRetriever(store, top_m=2, require_exact_action=True, w_rec=1e6)
    out = ret.query_step(
        k0.unsqueeze(0),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        _meta(),
    )
    assert out.retrieved_indices[0].tolist() == [0, -1]
    assert out.valid_mask[0].tolist() == [True, False]


# ---------------------------------------------------------------------------
# R8: Bridge unscaled KV + log(weights) attention prior & MPS parity
# ---------------------------------------------------------------------------


def test_r8_bridge_unscaled_kv_log_prior_and_mps() -> None:
    D = 16
    bridge = MemoryConditionedBridge(latent_dim=D, num_heads=4, num_mem_tokens=4, init_alpha_mem=0.5)
    z_base = torch.randn((2, 4, D), dtype=torch.float32)
    deltas = torch.randn((2, 2, 4, D), dtype=torch.float32)
    valid = torch.tensor([[True, True], [True, False]])

    from acwl.memory.retriever import RetrievedMemoryBatch

    w_peaked = torch.tensor([[0.99, 0.01], [1.0, 0.0]], dtype=torch.float32)
    w_flat = torch.tensor([[0.50, 0.50], [1.0, 0.0]], dtype=torch.float32)
    out_peaked = bridge(
        z_base,
        RetrievedMemoryBatch(
            outcome_deltas=deltas,
            weights=w_peaked,
            valid_mask=valid,
            max_similarity=torch.tensor([0.9, 0.9]),
            mean_surprise=torch.tensor([1.0, 1.0]),
            retrieved_indices=torch.tensor([[0, 1], [0, -1]]),
        ),
    )
    out_flat = bridge(
        z_base,
        RetrievedMemoryBatch(
            outcome_deltas=deltas,
            weights=w_flat,
            valid_mask=valid,
            max_similarity=torch.tensor([0.9, 0.9]),
            mean_surprise=torch.tensor([1.0, 1.0]),
            retrieved_indices=torch.tensor([[0, 1], [0, -1]]),
        ),
    )
    assert torch.isfinite(out_peaked.z_hat_mem).all()
    assert not torch.allclose(out_peaked.z_hat_mem[0], out_flat.z_hat_mem[0])

    # Zeroed weight slot is safely masked with finite backward gradients
    w_zero = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    z_req = z_base.clone().requires_grad_(True)
    out_zero = bridge(
        z_req,
        RetrievedMemoryBatch(
            outcome_deltas=deltas,
            weights=w_zero,
            valid_mask=valid,
            max_similarity=torch.tensor([0.9, 0.9]),
            mean_surprise=torch.tensor([1.0, 1.0]),
            retrieved_indices=torch.tensor([[0, 1], [0, -1]]),
        ),
    )
    out_zero.z_hat_mem.sum().backward()
    assert torch.isfinite(z_req.grad).all()

    if torch.backends.mps.is_available():
        mps_bridge = MemoryConditionedBridge(latent_dim=D, num_heads=4, num_mem_tokens=4, init_alpha_mem=0.5).to("mps")
        mps_out = mps_bridge(
            z_base.to("mps"),
            RetrievedMemoryBatch(
                outcome_deltas=deltas.to("mps"),
                weights=w_zero.to("mps"),
                valid_mask=valid.to("mps"),
                max_similarity=torch.tensor([0.9, 0.9], device="mps"),
                mean_surprise=torch.tensor([1.0, 1.0], device="mps"),
                retrieved_indices=torch.tensor([[0, 1], [0, -1]], device="mps"),
            ),
        )
        assert bool(torch.isfinite(mps_out.z_hat_mem).all().item())


# ---------------------------------------------------------------------------
# R9: Config bound surprise_ema_decay < 1.0
# ---------------------------------------------------------------------------


def test_r9_surprise_ema_decay_upper_open() -> None:
    with pytest.raises(ValueError, match="surprise_ema_decay"):
        M3MemoryConfig(surprise_ema_decay=1.0)
    cfg = M3MemoryConfig(surprise_ema_decay=0.999)
    assert cfg.surprise_ema_decay == pytest.approx(0.999)


# ---------------------------------------------------------------------------
# R2, R3, R10: Calibration training, real metrics, and 3-way split validation
# ---------------------------------------------------------------------------


def test_r10_three_way_split_disjoint_and_rejects_under_3_states() -> None:
    with pytest.raises(ValueError, match="need >= 3"):
        _split_three_way_counterfactual(
            [
                {"starting_state_id": "s0", "episode_key": ("E", "r0", 0)},
                {"starting_state_id": "s1", "episode_key": ("E", "r0", 1)},
            ],
            val_fraction=0.2,
            test_fraction=0.2,
            seed=42,
        )

    entries = [
        {"starting_state_id": f"s{i}", "episode_key": ("E", "r0", i * 2 + j)}
        for i in range(6)
        for j in range(2)
    ]
    tr, va, te, meta = _split_three_way_counterfactual(
        entries, val_fraction=0.2, test_fraction=0.2, seed=42
    )
    assert tr and va and te
    assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te)
    s_tr = set(meta["train_starting_state_ids"])
    s_va = set(meta["val_starting_state_ids"])
    s_te = set(meta["test_starting_state_ids"])
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)


def test_r2_r3_calibration_trains_bridge_and_metrics_are_authentic(tmp_path: Path) -> None:
    cfg = M3ExperimentConfig(
        experiment_name="r2_r3_check",
        milestone="M3",
        env=EnvConfig(
            backend="minigrid",
            env_id="MiniGrid-DoorKey-5x5-v0",
            max_steps=16,
            include_goal=False,
            collect_diagnostics=False,
            action_repeat=1,
        ),
        model=M2ModelConfig(
            channels=(8, 16, 32, 32),
            latent_dim=32,
            predictor_hidden_dim=32,
            action_embed_dim=16,
            context_length=4,
            include_goal=False,
            normalize_features=True,
        ),
        loss=M2LossConfig(prediction_horizon=2, one_step_weight=0.5),
        training=M2TrainingConfig(
            batch_size=8,
            learning_rate=1e-2,
            num_steps=4,
            val_every=2,
            checkpoint_every=4,
            val_fraction=0.2,
            seed=42,
            device="cpu",
            replay_dir=str(tmp_path / "replay"),
            output_dir=str(tmp_path / "out"),
            collect_episodes=6,
        ),
        memory=M3MemoryConfig(
            capacity=64,
            key_grid_size=2,
            value_grid_size=2,
            num_heads=4,
            init_alpha_mem=0.0,
            calibration_key_grid_candidates=(2, 4),
            calibration_sim_floor_candidates=(0.0, 0.5),
            calibration_tau_outcome_candidates=(0.90, 0.99),
            calibration_train_steps=4,
        ),
        test_fraction=0.2,
        eval_seeds=(42,),
    )
    summary = run_m3_experiment(cfg, counterfactual_num_states=6)

    # R10: 3-way split metadata persisted & disjoint + counterfactual_3way_index.json consistency
    split_file = tmp_path / "out" / "split_membership.json"
    assert split_file.exists()
    split_data = json.loads(split_file.read_text(encoding="utf-8"))
    assert split_data["num_train_episodes"] > 0
    assert split_data["num_val_episodes"] > 0
    assert split_data["num_test_episodes"] > 0

    cf3_file = tmp_path / "out" / "counterfactual_3way_index.json"
    assert cf3_file.exists()
    cf3 = json.loads(cf3_file.read_text(encoding="utf-8"))
    tr_eps = {tuple(k) for k in cf3["train_episode_keys"]}
    va_eps = {tuple(k) for k in cf3["val_episode_keys"]}
    te_eps = {tuple(k) for k in cf3["test_episode_keys"]}
    assert tr_eps and va_eps and te_eps
    assert tr_eps.isdisjoint(va_eps) and tr_eps.isdisjoint(te_eps) and va_eps.isdisjoint(te_eps)
    ep_to_split = {
        **{k: "train" for k in tr_eps},
        **{k: "val" for k in va_eps},
        **{k: "test" for k in te_eps},
    }

    tr_states = set(cf3["train_starting_state_ids"])
    va_states = set(cf3["val_starting_state_ids"])
    te_states = set(cf3["test_starting_state_ids"])
    assert tr_states and va_states and te_states
    assert tr_states.isdisjoint(va_states) and tr_states.isdisjoint(te_states) and va_states.isdisjoint(te_states)
    state_to_split = {
        **{s: "train" for s in tr_states},
        **{s: "val" for s in va_states},
        **{s: "test" for s in te_states},
    }

    flat_by_ep: dict[tuple[str, str, int], tuple[str, str]] = {}
    for sample in cf3["samples"]:
        ep_k = (sample["env_id"], sample["run_id"], int(sample["episode_id"]))
        sid = sample["starting_state_id"]
        sp = sample["split"]
        assert sp in {"train", "val", "test"}
        assert ep_to_split[ep_k] == sp
        assert state_to_split[sid] == sp
        flat_by_ep[ep_k] = (sid, sp)

    assert len(cf3["groups"]) == len(state_to_split)
    seen_nested_eps: set[tuple[str, str, int]] = set()
    for grp in cf3["groups"]:
        g_sid = grp["starting_state_id"]
        g_sp = grp["split"]
        assert state_to_split[g_sid] == g_sp
        for nested in grp["samples"]:
            n_ep = (nested["env_id"], nested["run_id"], int(nested["episode_id"]))
            assert nested["starting_state_id"] == g_sid
            assert nested["split"] == g_sp
            assert flat_by_ep[n_ep] == (g_sid, g_sp)
            seen_nested_eps.add(n_ep)
    assert seen_nested_eps == set(flat_by_ep.keys())

    # R2: calibration trained bridge and evaluated all grid combinations
    cal = summary["calibration"]
    assert cal["calibrated"] is True
    assert len(cal["trials"]) == 8  # 2 key_grids * 2 sim_floors * 2 tau_outcome_dedups
    assert all(t["train_steps"] == 4 for t in cal["trials"])
    assert any(abs(float(t["alpha_mem_final"])) > 0.0 for t in cal["trials"])

    # R3: metrics are not aliased to val_1step_loss / val_retrieval_hit_rate
    seed_conds = summary["per_seed"]["42"]
    surp = seed_conds["episodic_surprise_prioritized"]
    if surp["static_toggle_available"] == 1.0:
        assert not math.isclose(surp["static_toggle_h1"], surp["val_1step_loss"], abs_tol=1e-12)
    if surp["distinct_outcome_available"] == 1.0:
        assert surp["distinct_outcome_probes"] > 0.0
        assert not math.isclose(
            surp["distinct_outcome_top1"], surp["val_retrieval_hit_rate"], abs_tol=1e-12
        )


def test_r3_counterfactual_ranking_uses_only_anchor_and_verifies_context(
    tmp_path: Path,
) -> None:
    def _frame(v: int) -> np.ndarray:
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr[..., 0] = v % 256
        arr[..., 1] = (v * 3 + 5) % 256
        arr[..., 2] = (v * 7 + 11) % 256
        return arr

    replay_dir = tmp_path / "cf_anchor_replay"
    store = EpisodeReplayStore(replay_dir)
    env_id = "E"
    run_id = "cf"

    # Two branches from same starting_state_id="s_anchor", identical prefix (step 0 -> step 1),
    # diverging at anchor_step_id=1 (action 0 vs action 1), then different continuations at steps 2 & 3!
    f_prefix0 = _frame(10)
    f_s0 = _frame(20)
    branches = [
        (0, 0, _frame(50), [(2, _frame(100)), (3, _frame(110))]),
        (1, 1, _frame(150), [(3, _frame(200)), (2, _frame(210))]),
    ]
    for ep_id, anchor_act, anchor_next_frame, cont_steps in branches:
        # Step 0: prefix transition (identical across both branches)
        store.add_transition(
            env_id=env_id,
            run_id=run_id,
            episode_id=ep_id,
            step_id=0,
            seed=42,
            obs_rgb=f_prefix0,
            next_obs_rgb=f_s0,
            action_native=2,
            action_token=2,
            action_repeat=1,
            reward=0.0,
            terminated=False,
            truncated=False,
        )
        # Step 1: intervention anchor transition (diverging action & outcome)
        store.add_transition(
            env_id=env_id,
            run_id=run_id,
            episode_id=ep_id,
            step_id=1,
            seed=42,
            obs_rgb=f_s0,
            next_obs_rgb=anchor_next_frame,
            action_native=anchor_act,
            action_token=anchor_act,
            action_repeat=1,
            reward=0.0,
            terminated=False,
            truncated=False,
        )
        # Steps 2..3: different continuation actions & outcomes
        cur_obs = anchor_next_frame
        for step_offset, (c_act, c_next) in enumerate(cont_steps, start=2):
            store.add_transition(
                env_id=env_id,
                run_id=run_id,
                episode_id=ep_id,
                step_id=step_offset,
                seed=42,
                obs_rgb=cur_obs,
                next_obs_rgb=c_next,
                action_native=c_act,
                action_token=c_act,
                action_repeat=1,
                reward=0.0,
                terminated=(step_offset == 3),
                truncated=False,
            )
            cur_obs = c_next

    spec = ActionSpaceSpec(
        space_type="Discrete",
        n=4,
        action_names=("left", "right", "forward", "toggle"),
    )
    model = WorldModel.from_action_space_spec(
        spec,
        channels=(8, 16, 32, 32),
        latent_dim=32,
        predictor_hidden_dim=32,
        action_embed_dim=16,
    )

    ep0: EpisodeKey = (env_id, run_id, 0)
    ep1: EpisodeKey = (env_id, run_id, 1)

    # 1) With anchor_step_by_episode={ep0: 1, ep1: 1}: ONLY the 2 anchor transitions contribute!
    sampler_with_anchor = M3ReplaySampler(
        store,
        context_length=2,
        horizon=1,
        split_tag="test",
        episode_keys=(ep0, ep1),
        starting_state_id_by_episode={ep0: "s_anchor", ep1: "s_anchor"},
        anchor_step_by_episode={ep0: 1, ep1: 1},
    )
    res_anchor = evaluate_counterfactual_ranking(model, sampler_with_anchor)
    assert res_anchor["distinct_outcome_available"] == 1.0
    assert res_anchor["distinct_outcome_probes"] == 2.0
    assert res_anchor["distinct_outcome_chance"] == pytest.approx(0.5)
    assert math.isfinite(res_anchor["distinct_outcome_top1"])

    # 2) Without anchor metadata: MUST NOT silently group non-anchor transitions by starting_state_id!
    sampler_no_anchor = M3ReplaySampler(
        store,
        context_length=2,
        horizon=1,
        split_tag="test",
        episode_keys=(ep0, ep1),
        starting_state_id_by_episode={ep0: "s_anchor", ep1: "s_anchor"},
    )
    res_no_anchor = evaluate_counterfactual_ranking(model, sampler_no_anchor)
    assert res_no_anchor["distinct_outcome_available"] == 0.0
    assert res_no_anchor["distinct_outcome_probes"] == 0.0
    assert math.isnan(res_no_anchor["distinct_outcome_top1"])
    assert math.isnan(res_no_anchor["distinct_outcome_chance"])

    # 3) Inconsistent starting context across branches sharing starting_state_id MUST fail loudly!
    bad_store = EpisodeReplayStore(tmp_path / "cf_bad_ctx_replay")
    for ep_id, ctx_val, act_val, next_val in ((0, 10, 0, 50), (1, 99, 1, 150)):
        bad_store.add_transition(
            env_id=env_id,
            run_id=run_id,
            episode_id=ep_id,
            step_id=0,
            seed=42,
            obs_rgb=_frame(ctx_val),
            next_obs_rgb=_frame(next_val),
            action_native=act_val,
            action_token=act_val,
            action_repeat=1,
            reward=0.0,
            terminated=True,
            truncated=False,
        )
    bad_sampler = M3ReplaySampler(
        bad_store,
        context_length=1,
        horizon=1,
        split_tag="test",
        episode_keys=(ep0, ep1),
        starting_state_id_by_episode={ep0: "s_bad", ep1: "s_bad"},
        anchor_step_by_episode={ep0: 0, ep1: 0},
    )
    with pytest.raises(ValueError, match="Inconsistent starting context"):
        evaluate_counterfactual_ranking(model, bad_sampler)
