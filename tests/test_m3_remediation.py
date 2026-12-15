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
from acwl.data.storage import EpisodeKey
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

    # R10: 3-way split metadata persisted & disjoint
    split_file = tmp_path / "out" / "split_membership.json"
    assert split_file.exists()
    split_data = json.loads(split_file.read_text(encoding="utf-8"))
    assert split_data["num_train_episodes"] > 0
    assert split_data["num_val_episodes"] > 0
    assert split_data["num_test_episodes"] > 0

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
