"""Unit and regression tests for M3 Validation V3 experiments."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from acwl.contracts.types import ActionSpaceSpec
from acwl.data.storage import EpisodeKey, EpisodeReplayStore
from acwl.memory.episodic import EpisodicMemoryStore
from acwl.memory.keys import compute_outcome_delta, project_spatial_key
from acwl.memory.retriever import MemoryRetriever
from acwl.models.memory_bridge import MemoryConditionedBridge
from acwl.models.memory_world_model import MemoryAugmentedWorldModel
from acwl.models.world_model import WorldModel
from acwl.training.m3_dataset import M3ReplaySampler
from acwl.training.m3_v3_experiments import (
    V3_CAUSALITY_CONDITIONS,
    compute_paired_v3_statistics,
    evaluate_action_outcome_understanding,
    evaluate_per_starting_state_v3,
    holm_bonferroni_adjust,
    populate_store_with_policy,
)


def _frame(v: int) -> np.ndarray:
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[..., 0] = (v * 17) % 256
    arr[..., 1] = (v * 31 + 13) % 256
    arr[..., 2] = (v * 47 + 29) % 256
    return arr


def _make_counterfactual_replay(tmp_path: Path) -> tuple[
    EpisodeReplayStore,
    tuple[EpisodeKey, ...],
    tuple[EpisodeKey, ...],
    dict[EpisodeKey, str],
    dict[EpisodeKey, int],
]:
    """Build a small replay with multiple starting states, static no-ops, and distinct outcomes."""
    store = EpisodeReplayStore(tmp_path / "replay")
    sid_map: dict[EpisodeKey, str] = {}
    anc_map: dict[EpisodeKey, int] = {}
    tr_keys: list[EpisodeKey] = []
    te_keys: list[EpisodeKey] = []

    ep_counter = 0
    # 3 train starting states + 3 test starting states, 4 actions each:
    # action 0 & 1 are static (obs_next == obs_cur), action 2 & 3 produce distinct next frames.
    for split, state_ids in (("train", ("s_tr_0", "s_tr_1", "s_tr_2")), ("test", ("s_te_0", "s_te_1", "s_te_2"))):
        for s_idx, sid in enumerate(state_ids):
            base_val = (10 if split == "train" else 50) + s_idx * 7
            for act in range(4):
                ep_key: EpisodeKey = ("MiniGrid-DoorKey-5x5-v0", "r0", ep_counter)
                ep_counter += 1
                sid_map[ep_key] = sid
                anc_map[ep_key] = 0
                if split == "train":
                    tr_keys.append(ep_key)
                else:
                    te_keys.append(ep_key)
                cur_obs = _frame(base_val)
                next_obs = cur_obs.copy() if act in (0, 1) else _frame(base_val + act * 19)
                store.add_transition(
                    env_id=ep_key[0],
                    run_id=ep_key[1],
                    episode_id=ep_key[2],
                    step_id=0,
                    seed=200 + ep_counter,
                    obs_rgb=cur_obs,
                    next_obs_rgb=next_obs,
                    action_native=act,
                    action_token=act,
                    action_repeat=1,
                    reward=0.0,
                    terminated=False,
                    truncated=False,
                )
                store.add_transition(
                    env_id=ep_key[0],
                    run_id=ep_key[1],
                    episode_id=ep_key[2],
                    step_id=1,
                    seed=200 + ep_counter,
                    obs_rgb=next_obs,
                    next_obs_rgb=_frame(base_val + 100 + act),
                    action_native=(act + 1) % 4,
                    action_token=(act + 1) % 4,
                    action_repeat=1,
                    reward=0.0,
                    terminated=True,
                    truncated=False,
                )
    return store, tuple(tr_keys), tuple(te_keys), sid_map, anc_map


def _build_m3_model(
    store: EpisodicMemoryStore,
    *,
    alpha_init: float = 0.5,
) -> MemoryAugmentedWorldModel:
    spec = ActionSpaceSpec(space_type="Discrete", n=4, action_names=("left", "right", "forward", "pickup"))
    base = WorldModel.from_action_space_spec(
        spec, channels=(8, 16, 32, 32), latent_dim=32, predictor_hidden_dim=32, action_embed_dim=16
    )
    bridge = MemoryConditionedBridge(latent_dim=32, num_heads=4, num_mem_tokens=4, init_alpha_mem=alpha_init)
    retriever = MemoryRetriever(store, sim_floor=-1.0, top_m=4)
    return MemoryAugmentedWorldModel(
        base_model=base,
        bridge=bridge,
        retriever=retriever,
        key_grid_size=2,
        value_grid_size=2,
        freeze_base_model=True,
        retrieval_scope="k0_only",
    )


def test_v3_all_8_eval_modes_and_causal_mechanisms(tmp_path: Path) -> None:
    replay, tr_keys, te_keys, sid_map, anc_map = _make_counterfactual_replay(tmp_path)
    tr_sampler = M3ReplaySampler(
        replay,
        context_length=1,
        horizon=1,
        split_tag="train",
        episode_keys=tr_keys,
        starting_state_id_by_episode=sid_map,
        anchor_step_by_episode=anc_map,
    )
    te_sampler = M3ReplaySampler(
        replay,
        context_length=1,
        horizon=1,
        split_tag="test",
        episode_keys=te_keys,
        starting_state_id_by_episode=sid_map,
        anchor_step_by_episode=anc_map,
    )

    mem_store = EpisodicMemoryStore(capacity=64, latent_dim=32, key_grid_size=2, value_grid_size=2, num_actions=4)
    model = _build_m3_model(mem_store, alpha_init=0.5)
    model.eval()
    acc = populate_store_with_policy(model.base_model, tr_sampler, mem_store, policy="uniform", seed=42)
    assert acc["inserted"] > 0

    batch = next(te_sampler.iter_batches(8, shuffle=False))
    out_by_mode = {}
    for _, eval_mode in V3_CAUSALITY_CONDITIONS:
        ctx_actions = batch.context_actions if batch.context_actions.shape[1] > 0 else None
        out = model(
            context_obs_hwc=batch.context_obs,
            rollout_actions=batch.rollout_actions,
            target_obs_hwc=batch.target_obs,
            context_actions=ctx_actions,
            context_mask=batch.context_mask,
            action_mask=batch.valid_mask,
            action_repeats=batch.action_repeats,
            query_meta=batch.to_query_metadata(for_training=False),
            eval_mode=eval_mode,  # type: ignore[arg-type]
            eval_seed=42,
        )
        assert torch.isfinite(out.pred_latents).all()
        assert torch.isfinite(out.gate_values).all()
        out_by_mode[eval_mode] = out

    # zeroed_bridge must zero out gates and match base_model exactly
    assert torch.all(out_by_mode["zeroed_bridge"].gate_values == 0.0)
    # memory_content_permutation must preserve exact gate_values (similarity weights) vs normal
    assert torch.allclose(
        out_by_mode["memory_content_permutation"].gate_values,
        out_by_mode["normal"].gate_values,
        atol=1e-6,
    )
    # random_retrieval and irrelevant_state must produce finite, non-zeroed gates when memory exists
    assert float(out_by_mode["random_retrieval"].gate_values.abs().max().item()) > 0.0
    assert float(out_by_mode["irrelevant_state"].gate_values.abs().max().item()) > 0.0


def test_random_retrieval_only_samples_train_slots() -> None:
    from acwl.memory.retriever import MemoryQueryMetadata

    store = EpisodicMemoryStore(
        capacity=16,
        latent_dim=8,
        key_grid_size=2,
        value_grid_size=2,
        num_actions=4,
        allow_online_records=True,
        allowed_splits=("train", "online"),
    )
    # Insert 2 train slots and 2 online slots
    for idx, split in enumerate(("train", "train", "online", "online")):
        sk = torch.zeros((32,), dtype=torch.float32)
        sk[idx] = 1.0
        store.add(
            env_id="MiniGrid-DoorKey-5x5-v0",
            split_tag=split,  # type: ignore[arg-type]
            episode_key=("MiniGrid-DoorKey-5x5-v0", "r0", idx),
            step_id=0,
            starting_state_id=f"s{idx}",
            obs_frame_id=f"f_{idx}_0",
            next_obs_frame_id=f"f_{idx}_1",
            state_key=sk,
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=torch.ones((4, 8), dtype=torch.float32) * (idx + 1),
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.0,
            surprise=0.0,
            salience=0.0,
            encoder_step=0,
        )
    spec = ActionSpaceSpec(space_type="Discrete", n=4, action_names=("a", "b", "c", "d"))
    base = WorldModel.from_action_space_spec(
        spec, channels=(4, 8, 8, 8), latent_dim=8, predictor_hidden_dim=8, action_embed_dim=4
    )
    bridge = MemoryConditionedBridge(latent_dim=8, num_heads=2, num_mem_tokens=4, init_alpha_mem=0.5)
    retriever = MemoryRetriever(store, sim_floor=-1.0, top_m=2)
    model = MemoryAugmentedWorldModel(
        base_model=base, bridge=bridge, retriever=retriever, key_grid_size=2, value_grid_size=2, freeze_base_model=True
    )
    model.eval()

    obs = torch.randint(0, 255, (2, 1, 32, 32, 3), dtype=torch.uint8)
    acts = torch.zeros((2, 1), dtype=torch.long)
    qmeta = MemoryQueryMetadata(
        env_ids=("MiniGrid-DoorKey-5x5-v0", "MiniGrid-DoorKey-5x5-v0"),
        split_tag="test",
        episode_keys=(("MiniGrid-DoorKey-5x5-v0", "r0", 99), ("MiniGrid-DoorKey-5x5-v0", "r0", 100)),
        anchor_steps=torch.tensor([0, 0], dtype=torch.int64),
        starting_state_ids=("s_te_0", "s_te_1"),
        query_frame_ids=("f_99_0", "f_100_0"),
        target_frame_ids=None,
    )
    out = model(
        context_obs_hwc=obs,
        rollout_actions=acts,
        query_meta=qmeta,
        eval_mode="random_retrieval",
        eval_seed=7,
    )
    assert out.retrieved_k0 is not None
    # Slots 2 and 3 are 'online' and must never be sampled
    valid_slots = out.retrieved_k0.retrieved_indices[out.retrieved_k0.valid_mask].tolist()
    assert len(valid_slots) > 0
    assert all(s in (0, 1) for s in valid_slots)


def test_evaluate_action_outcome_understanding_separates_static_and_dedup(tmp_path: Path) -> None:
    replay, tr_keys, te_keys, sid_map, anc_map = _make_counterfactual_replay(tmp_path)
    te_sampler = M3ReplaySampler(
        replay,
        context_length=1,
        horizon=1,
        split_tag="test",
        episode_keys=te_keys,
        starting_state_id_by_episode=sid_map,
        anchor_step_by_episode=anc_map,
    )
    mem_store = EpisodicMemoryStore(capacity=32, latent_dim=32, key_grid_size=2, value_grid_size=2, num_actions=4)
    model = _build_m3_model(mem_store, alpha_init=0.0)

    res = evaluate_action_outcome_understanding(
        model,
        te_sampler,
        action_names=("left", "right", "forward", "pickup"),
        anchor_step_by_episode=anc_map,
        starting_state_id_by_episode=sid_map,
        mode="zeroed_bridge",
    )
    assert res["available"] is True
    # Each of 3 test states has 2 static actions (0, 1) and 2 state-changing actions (2, 3) -> 6 each
    assert res["static_count"] == 6
    assert res["state_changing_count"] == 6
    assert math.isfinite(res["static_loss"])
    assert math.isfinite(res["state_changing_loss"])
    assert res["pairwise_chance"] == pytest.approx(0.5)
    # 3 distinct outcomes per state (1 merged static cluster + 2 state-changing) -> chance = 1/3
    assert res["dedup_probes"] == 9
    assert res["dedup_chance"] == pytest.approx(1.0 / 3.0)
    assert set(res["per_action"].keys()) == {"left", "right", "forward", "pickup"}
    assert set(res["per_state"].keys()) == {"s_te_0", "s_te_1", "s_te_2"}


def test_populate_store_with_policy_accounting(tmp_path: Path) -> None:
    replay, tr_keys, _, sid_map, anc_map = _make_counterfactual_replay(tmp_path)
    tr_sampler = M3ReplaySampler(
        replay,
        context_length=1,
        horizon=1,
        split_tag="train",
        episode_keys=tr_keys,
        starting_state_id_by_episode=sid_map,
        anchor_step_by_episode=anc_map,
    )
    spec = ActionSpaceSpec(space_type="Discrete", n=4, action_names=("left", "right", "forward", "pickup"))
    base = WorldModel.from_action_space_spec(
        spec, channels=(8, 16, 32, 32), latent_dim=32, predictor_hidden_dim=32, action_embed_dim=16
    )

    for policy in ("uniform", "surprise_prioritized", "random_admission", "diversity_aware"):
        store = EpisodicMemoryStore(
            capacity=8,
            latent_dim=32,
            key_grid_size=2,
            value_grid_size=2,
            num_actions=4,
            tau_insert=0.0 if policy != "surprise_prioritized" else 0.0,
        )
        acc = populate_store_with_policy(base, tr_sampler, store, policy=policy, admission_prob=0.5, seed=42)
        assert acc["proposed"] == (
            acc["inserted"] + acc["merged"] + acc["rejected_duplicate"] + acc["skipped_admission"]
        )
        assert acc["retained"] == len(store)
        assert acc["retained"] <= 8
        assert acc["evicted"] >= 0


def test_holm_bonferroni_and_paired_v3_statistics(tmp_path: Path) -> None:
    adj = holm_bonferroni_adjust({"a": 0.01, "b": 0.04, "c": 0.20})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["b"] == pytest.approx(0.08)
    assert adj["c"] == pytest.approx(0.20)

    replay, tr_keys, te_keys, sid_map, anc_map = _make_counterfactual_replay(tmp_path)
    te_sampler = M3ReplaySampler(
        replay,
        context_length=1,
        horizon=1,
        split_tag="test",
        episode_keys=te_keys,
        starting_state_id_by_episode=sid_map,
        anchor_step_by_episode=anc_map,
    )
    mem_store = EpisodicMemoryStore(capacity=32, latent_dim=32, key_grid_size=2, value_grid_size=2, num_actions=4)
    model = _build_m3_model(mem_store, alpha_init=0.0)
    per_state_normal = evaluate_per_starting_state_v3(
        model, te_sampler, starting_state_id_by_episode=sid_map, mode="normal"
    )
    per_state_zero = evaluate_per_starting_state_v3(
        model, te_sampler, starting_state_id_by_episode=sid_map, mode="zeroed_bridge"
    )
    stats = compute_paired_v3_statistics(
        {"correct_retrieval": per_state_normal, "zeroed_memory_bridge": per_state_zero},
        reference_cond="correct_retrieval",
    )
    key = "correct_retrieval_minus_zeroed_memory_bridge"
    assert key in stats
    assert stats[key]["n_states"] == 3
    assert stats[key]["mean_diff"] == pytest.approx(0.0)
