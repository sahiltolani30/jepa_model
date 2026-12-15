"""Leakage prevention tests for M3 episodic memory (R3/R4/R6 and Phase A k0_only)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from acwl.memory import (
    EpisodicMemoryStore,
    MemoryQueryMetadata,
    MemoryRetriever,
)


def _basis_key(dim: int, idx: int) -> torch.Tensor:
    vec = torch.zeros(dim, dtype=torch.float32)
    vec[idx] = 1.0
    return vec


def test_counterfactual_sibling_starting_state_isolation() -> None:
    """Branch b with starting_state_id=S receives 0 hits from 6 siblings sharing S."""
    D = 8
    key_dim = 4 * D
    store = EpisodicMemoryStore(
        capacity=16,
        latent_dim=D,
        key_grid_size=2,
        value_grid_size=2,
        num_actions=7,
        tau_dedup=0.9999,
    )
    k_shared = _basis_key(key_dim, 0)
    delta_sib = torch.ones((4, D), dtype=torch.float32) * 0.5
    delta_other = torch.ones((4, D), dtype=torch.float32) * -0.25

    # Insert 6 sibling branches sharing starting_state_id="cf_state_0000" with distinct orthogonal deltas
    for sib_action in range(1, 7):
        delta_sib_i = torch.zeros((4, D), dtype=torch.float32)
        delta_sib_i[:, sib_action] = 0.5
        store.add(
            env_id="MiniGrid-DoorKey-5x5-v0",
            split_tag="train",
            episode_key=("MiniGrid-DoorKey-5x5-v0", "cf_run", sib_action),
            step_id=2,
            starting_state_id="cf_state_0000",
            obs_frame_id="frame_anchor",
            next_obs_frame_id=f"frame_sib_{sib_action}",
            state_key=k_shared,
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=delta_sib_i,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.1,
            encoder_step=0,
            current_step=sib_action,
            force_insert=True,
        )

    retriever = MemoryRetriever(store, top_m=4, sim_floor=0.0)
    query_meta = MemoryQueryMetadata(
        env_ids=("MiniGrid-DoorKey-5x5-v0",),
        split_tag="train",
        episode_keys=(("MiniGrid-DoorKey-5x5-v0", "cf_run", 0),),
        anchor_steps=torch.tensor([2], dtype=torch.int64),
        starting_state_ids=("cf_state_0000",),
        query_frame_ids=("frame_anchor",),
        target_frame_ids=("frame_target_0",),
        exclude_exact_clones=True,
    )
    out_blocked = retriever.query_step(
        k_shared.unsqueeze(0),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        query_meta,
    )
    assert bool(out_blocked.valid_mask.any().item()) is False
    assert torch.equal(out_blocked.retrieved_indices, torch.full((1, 4), -1, dtype=torch.int64))
    assert float(out_blocked.max_similarity[0].item()) == 0.0

    # Add a distinct non-sibling episode with starting_state_id="cf_state_0001" -> retrieved cleanly
    store.add(
        env_id="MiniGrid-DoorKey-5x5-v0",
        split_tag="train",
        episode_key=("MiniGrid-DoorKey-5x5-v0", "cf_run", 99),
        step_id=2,
        starting_state_id="cf_state_0001",
        obs_frame_id="frame_anchor",
        next_obs_frame_id="frame_other_next",
        state_key=k_shared,
        action_token=0,
        action_repeat=1,
        outcome_delta_compact=delta_other,
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=1.0,
        salience=0.1,
        encoder_step=0,
        current_step=10,
        force_insert=True,
    )
    out_ok = retriever.query_step(
        k_shared.unsqueeze(0),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        query_meta,
    )
    assert out_ok.valid_mask[0].tolist() == [True, False, False, False]
    assert int(out_ok.retrieved_indices[0, 0].item()) == 6
    assert torch.allclose(out_ok.outcome_deltas[0, 0], delta_other)


def test_anchor_step_blocks_current_and_future_same_episode_transitions() -> None:
    """V3.2 R4.2 mandatory adversarial test: anchor t blocks mem.step_id >= t even with exclude_exact_clones=False."""
    D = 8
    key_dim = 4 * D
    ep0 = ("MiniGrid-DoorKey-5x5-v0", "run0", 0)
    k_same = _basis_key(key_dim, 0)
    k_other = _basis_key(key_dim, 1)
    delta_a = torch.ones((4, D), dtype=torch.float32) * 0.25
    delta_future = torch.ones((4, D), dtype=torch.float32) * -0.75
    delta_bg = torch.ones((4, D), dtype=torch.float32) * 0.05

    store = EpisodicMemoryStore(
        capacity=16,
        latent_dim=D,
        key_grid_size=2,
        value_grid_size=2,
        num_actions=7,
        tau_dedup=0.99999,
    )
    slot_for_step3 = -1
    for step_id in range(8):
        if step_id == 3:
            s_key, d_val = k_same, delta_a
        elif step_id in (5, 7):
            s_key, d_val = k_same, delta_future
        else:
            s_key, d_val = k_other, delta_bg
        store.add(
            env_id="MiniGrid-DoorKey-5x5-v0",
            split_tag="train",
            episode_key=ep0,
            step_id=step_id,
            starting_state_id=None,
            obs_frame_id="same_frame" if step_id in (3, 5, 7) else f"bg_{step_id}",
            next_obs_frame_id=f"next_{step_id}",
            state_key=s_key,
            action_token=2,
            action_repeat=1,
            outcome_delta_compact=d_val,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.1,
            encoder_step=0,
            current_step=step_id,
            force_insert=True,
        )
        if step_id == 3:
            slot_for_step3 = len(store) - 1

    retriever = MemoryRetriever(store, top_m=4, sim_floor=0.5)
    # Query at anchor_steps=[5] with exclude_exact_clones=False -> ONLY step_id=3 is eligible!
    query_meta = MemoryQueryMetadata(
        env_ids=("MiniGrid-DoorKey-5x5-v0",),
        split_tag="val",
        episode_keys=(ep0,),
        anchor_steps=torch.tensor([5], dtype=torch.int64),
        starting_state_ids=(None,),
        query_frame_ids=("same_frame",),
        target_frame_ids=None,
        exclude_exact_clones=False,
    )
    out = retriever.query_step(
        k_same.unsqueeze(0),
        torch.tensor([2], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        query_meta,
    )
    assert int(out.retrieved_indices[0, 0].item()) == slot_for_step3
    assert math.isclose(float(out.weights[0, 0].item()), 1.0, abs_tol=1e-6)
    assert bool(out.valid_mask[0, 1:].any().item()) is False
    assert float(out.max_similarity[0].item()) >= 0.999999
    assert torch.allclose(out.outcome_deltas[0, 0], delta_a)

    # Now construct store WITHOUT step_id=3 (only future/current matches at step_id=5, 7 remain)
    store_future_only = EpisodicMemoryStore(
        capacity=16,
        latent_dim=D,
        key_grid_size=2,
        value_grid_size=2,
        num_actions=7,
        tau_dedup=0.99999,
    )
    for step_id in (0, 1, 2, 4, 5, 6, 7):
        store_future_only.add(
            env_id="MiniGrid-DoorKey-5x5-v0",
            split_tag="train",
            episode_key=ep0,
            step_id=step_id,
            starting_state_id=None,
            obs_frame_id="same_frame" if step_id in (5, 7) else f"bg_{step_id}",
            next_obs_frame_id=f"next_{step_id}",
            state_key=k_same if step_id in (5, 7) else k_other,
            action_token=2,
            action_repeat=1,
            outcome_delta_compact=delta_future if step_id in (5, 7) else delta_bg,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.1,
            encoder_step=0,
            current_step=step_id,
            force_insert=True,
        )
    retriever_future = MemoryRetriever(store_future_only, top_m=4, sim_floor=0.5)
    out_none = retriever_future.query_step(
        k_same.unsqueeze(0),
        torch.tensor([2], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        query_meta,
    )
    assert bool(out_none.valid_mask.any().item()) is False
    assert torch.equal(out_none.retrieved_indices, torch.full((1, 4), -1, dtype=torch.int64))
    assert torch.equal(out_none.weights, torch.zeros((1, 4), dtype=torch.float32))
    assert float(out_none.max_similarity[0].item()) == 0.0


def test_k0_only_lock_and_clone_target_frame_guards() -> None:
    """k_step > 0 returns empty under k0_only; exclude_exact_clones and target_frame_ids rules hold."""
    D = 8
    key_dim = 4 * D
    store = EpisodicMemoryStore(capacity=8, latent_dim=D, key_grid_size=2, value_grid_size=2, num_actions=5)
    k0 = _basis_key(key_dim, 0)
    delta = torch.zeros((4, D), dtype=torch.float32)
    delta[:, 0] = 0.3
    delta_c = torch.zeros((4, D), dtype=torch.float32)
    delta_c[:, 1] = 0.6  # orthogonal to delta so obs_A->obs_C stays distinct from obs_A->obs_B

    # Exact transition clone and non-clone at identical obs_frame_id & action_token
    store.add(
        env_id="E",
        split_tag="train",
        episode_key=("E", "r0", 0),
        step_id=0,
        starting_state_id=None,
        obs_frame_id="obs_A",
        next_obs_frame_id="obs_B",
        state_key=k0,
        action_token=1,
        action_repeat=1,
        outcome_delta_compact=delta,
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=1.0,
        salience=0.1,
        encoder_step=0,
        current_step=1,
        force_insert=True,
    )
    store.add(
        env_id="E",
        split_tag="train",
        episode_key=("E", "r0", 1),
        step_id=0,
        starting_state_id=None,
        obs_frame_id="obs_A",
        next_obs_frame_id="obs_C",  # different next_obs_frame_id -> NOT an exact transition clone
        state_key=k0,
        action_token=1,
        action_repeat=1,
        outcome_delta_compact=delta_c,
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=1.0,
        salience=0.1,
        encoder_step=0,
        current_step=2,
        force_insert=True,
    )

    with pytest.raises(ValueError):
        MemoryRetriever(store, retrieval_scope="all_k")  # type: ignore[arg-type]

    retriever = MemoryRetriever(store, top_m=4, retrieval_scope="k0_only")
    meta_train = MemoryQueryMetadata(
        env_ids=("E",),
        split_tag="train",
        episode_keys=(("E", "r1", 0),),
        anchor_steps=torch.tensor([0], dtype=torch.int64),
        starting_state_ids=(None,),
        query_frame_ids=("obs_A",),
        target_frame_ids=("obs_B",),
        exclude_exact_clones=True,
    )

    # k_step > 0 MUST return empty even with exact match in store
    out_k1 = retriever.query_step(
        k0.unsqueeze(0),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        meta_train,
        k_step=1,
    )
    assert bool(out_k1.valid_mask.any().item()) is False
    assert torch.equal(out_k1.retrieved_indices, torch.full((1, 4), -1, dtype=torch.int64))

    with pytest.raises(ValueError):
        retriever.query_step(
            k0.unsqueeze(0),
            torch.tensor([1], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int64),
            None,
            meta_train,
            k_step=-1,
        )

    # k_step == 0 excludes exact clone (slot 0: obs_A->obs_B) while keeping slot 1 (obs_A->obs_C)
    out_k0 = retriever.query_step(
        k0.unsqueeze(0),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        meta_train,
        k_step=0,
    )
    assert out_k0.valid_mask[0].tolist() == [True, False, False, False]
    assert int(out_k0.retrieved_indices[0, 0].item()) == 1

    # Missing target_frame_ids with exclude_exact_clones=True -> ValueError
    with pytest.raises(ValueError):
        retriever.query_step(
            k0.unsqueeze(0),
            torch.tensor([1], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int64),
            None,
            MemoryQueryMetadata(
                env_ids=("E",),
                split_tag="train",
                episode_keys=(("E", "r1", 0),),
                anchor_steps=torch.tensor([0], dtype=torch.int64),
                starting_state_ids=(None,),
                query_frame_ids=("obs_A",),
                target_frame_ids=None,
                exclude_exact_clones=True,
            ),
        )

    # Evaluation (exclude_exact_clones=False) MUST NOT carry target_frame_ids
    with pytest.raises(ValueError):
        retriever.query_step(
            k0.unsqueeze(0),
            torch.tensor([1], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int64),
            None,
            MemoryQueryMetadata(
                env_ids=("E",),
                split_tag="val",
                episode_keys=(("E", "r1", 0),),
                anchor_steps=torch.tensor([0], dtype=torch.int64),
                starting_state_ids=(None,),
                query_frame_ids=("obs_A",),
                target_frame_ids=("obs_B",),
                exclude_exact_clones=False,
            ),
        )


def test_val_test_split_rejection_and_eval_hit_immutability(tmp_path: Path) -> None:
    """val/test records can never enter EpisodicMemoryStore and val/test queries never mutate hit counters."""
    D = 8
    key_dim = 4 * D
    with pytest.raises(ValueError):
        EpisodicMemoryStore(capacity=4, latent_dim=D, allowed_splits=("train", "val"))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EpisodicMemoryStore(capacity=4, latent_dim=D, allowed_splits=("test",))  # type: ignore[arg-type]

    store = EpisodicMemoryStore(capacity=8, latent_dim=D, key_grid_size=2, value_grid_size=2, num_actions=4)
    k0 = _basis_key(key_dim, 0)
    delta = torch.ones((4, D), dtype=torch.float32) * 0.2

    for bad_split in ("val", "test"):
        with pytest.raises(ValueError):
            store.add(
                env_id="E",
                split_tag=bad_split,  # type: ignore[arg-type]
                episode_key=("E", "r0", 0),
                step_id=0,
                starting_state_id=None,
                obs_frame_id="f0",
                next_obs_frame_id="f1",
                state_key=k0,
                action_token=0,
                action_repeat=1,
                outcome_delta_compact=delta,
                reward=0.0,
                terminated=False,
                truncated=False,
                pred_error=0.1,
                surprise=1.0,
                salience=0.1,
                encoder_step=0,
                current_step=1,
            )

    store.add(
        env_id="E",
        split_tag="train",
        episode_key=("E", "tr", 0),
        step_id=0,
        starting_state_id=None,
        obs_frame_id="f0",
        next_obs_frame_id="f1",
        state_key=k0,
        action_token=0,
        action_repeat=1,
        outcome_delta_compact=delta,
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=1.0,
        salience=0.1,
        encoder_step=0,
        current_step=1,
    )

    # Tampered checkpoint with split_tag="val" must be rejected on load()
    ckpt_path = tmp_path / "tampered.pt"
    store.save(ckpt_path)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    payload["split_tags"] = ("val",)
    torch.save(payload, ckpt_path)
    with pytest.raises(ValueError):
        EpisodicMemoryStore.load(ckpt_path)

    retriever = MemoryRetriever(store, top_m=2)
    for eval_split in ("val", "test"):
        meta_eval = MemoryQueryMetadata(
            env_ids=("E",),
            split_tag=eval_split,  # type: ignore[arg-type]
            episode_keys=(("E", eval_split, 0),),
            anchor_steps=torch.tensor([0], dtype=torch.int64),
            starting_state_ids=(None,),
            query_frame_ids=("fq",),
            target_frame_ids=None,
            exclude_exact_clones=False,
        )
        with pytest.raises(ValueError):
            retriever.query_step(
                k0.unsqueeze(0),
                torch.tensor([0], dtype=torch.int64),
                torch.tensor([1], dtype=torch.int64),
                None,
                meta_eval,
                record_hits=True,
            )
        retriever.query_step(
            k0.unsqueeze(0),
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int64),
            None,
            meta_eval,
            record_hits=False,
        )
        assert int(store.hit_count[0].item()) == 0
        assert int(store.last_used_step[0].item()) == 1


def test_r6_online_memory_isolation_and_cross_episode_blocking() -> None:
    """V3.2 R6: online records fail closed by default, never enter val/test/train, and stay single-episode isolated."""
    D = 8
    key_dim = 4 * D
    k_online = _basis_key(key_dim, 0)
    k_train = _basis_key(key_dim, 1)
    delta_on = torch.ones((4, D), dtype=torch.float32) * 0.4
    delta_tr = torch.ones((4, D), dtype=torch.float32) * -0.4

    # Default store rejects split_tag="online"
    default_store = EpisodicMemoryStore(capacity=8, latent_dim=D, key_grid_size=2, value_grid_size=2, num_actions=4)
    with pytest.raises(ValueError):
        default_store.add(
            env_id="E",
            split_tag="online",
            episode_key=("E", "on", 1),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="f0",
            next_obs_frame_id="f1",
            state_key=k_online,
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=delta_on,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.1,
            encoder_step=0,
            current_step=1,
        )

    store = EpisodicMemoryStore(
        capacity=8,
        latent_dim=D,
        key_grid_size=2,
        value_grid_size=2,
        num_actions=4,
        allowed_splits=("train", "online"),
        allow_online_records=True,
    )
    store.add(
        env_id="E",
        split_tag="train",
        episode_key=("E", "tr", 0),
        step_id=0,
        starting_state_id=None,
        obs_frame_id="ftr0",
        next_obs_frame_id="ftr1",
        state_key=k_train,
        action_token=0,
        action_repeat=1,
        outcome_delta_compact=delta_tr,
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=1.0,
        salience=0.1,
        encoder_step=0,
        current_step=1,
    )
    store.add(
        env_id="E",
        split_tag="online",
        episode_key=("E", "on", 1),
        step_id=2,
        starting_state_id=None,
        obs_frame_id="fon0",
        next_obs_frame_id="fon1",
        state_key=k_online,
        action_token=0,
        action_repeat=1,
        outcome_delta_compact=delta_on,
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=1.0,
        salience=0.1,
        encoder_step=0,
        current_step=2,
    )

    retriever_eval_online_enabled = MemoryRetriever(
        store,
        top_m=2,
        sim_floor=0.5,
        allow_online_retrieval=True,
        allow_online_hit_updates=False,
    )

    # 1. val, test, and train queries MUST hard-mask online records out even with allow_online_retrieval=True
    for split in ("val", "test", "train"):
        meta_non_online = MemoryQueryMetadata(
            env_ids=("E",),
            split_tag=split,  # type: ignore[arg-type]
            episode_keys=(("E", "eval", 99),),
            anchor_steps=torch.tensor([10], dtype=torch.int64),
            starting_state_ids=(None,),
            query_frame_ids=("fq",),
            target_frame_ids=("ft",) if split == "train" else None,
            exclude_exact_clones=(split == "train"),
        )
        out = retriever_eval_online_enabled.query_step(
            k_online.unsqueeze(0),
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int64),
            None,
            meta_non_online,
        )
        assert bool(out.valid_mask.any().item()) is False

    # 2. Online Episode 2 MUST NOT retrieve online records from Episode 1
    meta_on_ep2 = MemoryQueryMetadata(
        env_ids=("E",),
        split_tag="online",
        episode_keys=(("E", "on", 2),),
        anchor_steps=torch.tensor([5], dtype=torch.int64),
        starting_state_ids=(None,),
        query_frame_ids=("fq",),
        target_frame_ids=None,
        exclude_exact_clones=False,
    )
    out_ep2 = retriever_eval_online_enabled.query_step(
        k_online.unsqueeze(0),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        meta_on_ep2,
    )
    assert bool(out_ep2.valid_mask.any().item()) is False

    # 3. Online Episode 1 at anchor_step=3 CAN retrieve step_id=2 when allow_online_retrieval=True,
    #    and record_hits=True is rejected unless allow_online_hit_updates=True.
    meta_on_ep1 = MemoryQueryMetadata(
        env_ids=("E",),
        split_tag="online",
        episode_keys=(("E", "on", 1),),
        anchor_steps=torch.tensor([3], dtype=torch.int64),
        starting_state_ids=(None,),
        query_frame_ids=("fq",),
        target_frame_ids=None,
        exclude_exact_clones=False,
    )
    out_ep1 = retriever_eval_online_enabled.query_step(
        k_online.unsqueeze(0),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        meta_on_ep1,
    )
    assert out_ep1.valid_mask[0].tolist() == [True, False]
    assert int(out_ep1.retrieved_indices[0, 0].item()) == 1

    with pytest.raises(ValueError):
        retriever_eval_online_enabled.query_step(
            k_online.unsqueeze(0),
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int64),
            None,
            meta_on_ep1,
            record_hits=True,
        )

    # 4. clear_online_records() leaves train records intact
    store.clear_online_records()
    assert len(store) == 1
    assert store.get_record(0).split_tag == "train"
    assert torch.allclose(store.get_record(0).outcome_delta_compact, delta_tr)
