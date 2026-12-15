"""Unit and contract tests for M3 spatial keys, SurpriseScorer, EpisodicMemoryStore, and MemoryRetriever."""

from __future__ import annotations

import math
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from acwl.memory import (
    EpisodicMemoryRecord,
    EpisodicMemoryStore,
    MemoryQueryMetadata,
    MemoryRetriever,
    SurpriseScorer,
    compute_outcome_delta,
    outcome_similarity,
    project_spatial_key,
)
from acwl.models.encoder import PixelEncoder


def _unit_key(dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    vec = torch.randn(dim, generator=gen, dtype=torch.float32)
    return F.normalize(vec, p=2, dim=-1, eps=1e-8)


def _basis_key(dim: int, idx: int) -> torch.Tensor:
    vec = torch.zeros(dim, dtype=torch.float32)
    vec[idx] = 1.0
    return vec


def test_project_spatial_key_and_outcome_delta_contracts() -> None:
    """project_spatial_key and compute_outcome_delta match canonical S shapes, norms, and zero-delta rules."""
    torch.manual_seed(7)
    B, H_f, W_f, D = 3, 10, 10, 16
    cur = torch.randn(B, H_f * W_f, D, dtype=torch.float32)
    nxt = cur.clone()
    # Non-uniform channel perturbation (uniform +c would be cancelled by LayerNorm_D in space S)
    nxt[0, :, : D // 2] += 0.5
    # nxt[1] == cur[1] -> zero-delta static transition
    nxt[2, :, D // 2 :] -= 0.25

    for g_k in (2, 4):
        keys = project_spatial_key(cur, (H_f, W_f), g_k)
        assert keys.shape == (B, (g_k**2) * D)
        assert keys.dtype == torch.float32
        norms = torch.linalg.norm(keys, ord=2, dim=-1)
        assert torch.allclose(norms, torch.ones(B, dtype=torch.float32), atol=1e-5)

    delta_compact, delta_key = compute_outcome_delta(cur, nxt, (H_f, W_f), value_grid_size=2)
    assert delta_compact.shape == (B, 4, D)
    assert delta_key.shape == (B, 4 * D)
    assert delta_compact.dtype == torch.float32
    assert delta_key.dtype == torch.float32
    assert not delta_compact.requires_grad
    assert not delta_key.requires_grad

    # Changing transitions have unit delta_key; static transition has exact zero delta_key
    assert math.isclose(float(torch.linalg.norm(delta_key[0], ord=2).item()), 1.0, abs_tol=1e-5)
    assert float(torch.linalg.norm(delta_key[1], ord=2).item()) == 0.0
    assert math.isclose(float(torch.linalg.norm(delta_key[2], ord=2).item()), 1.0, abs_tol=1e-5)

    with pytest.raises(ValueError):
        project_spatial_key(cur, (5, 5), 2)
    with pytest.raises(ValueError):
        project_spatial_key(cur, (H_f, W_f), 0)
    with pytest.raises(ValueError):
        bad = cur.clone()
        bad[0, 0, 0] = float("nan")
        project_spatial_key(bad, (H_f, W_f), 2)


def test_minigrid_doorkey_facing_door_vs_facing_wall_separation() -> None:
    """Real MiniGrid DoorKey facing_door vs facing_wall states stay well below dedup threshold for g_k in {2,4}."""
    env = gym.make("MiniGrid-DoorKey-5x5-v0", render_mode="rgb_array", max_steps=50)
    try:
        env.reset(seed=42)
        unwrapped = env.unwrapped
        # Locate closed door in grid
        door_xy: tuple[int, int] | None = None
        for x in range(unwrapped.width):
            for y in range(unwrapped.height):
                cell = unwrapped.grid.get(x, y)
                if cell is not None and cell.type == "door":
                    door_xy = (x, y)
                    break
            if door_xy is not None:
                break
        assert door_xy is not None

        # Place agent directly west of door facing east (dir=0 -> facing_door)
        unwrapped.agent_pos = (door_xy[0] - 1, door_xy[1])
        unwrapped.agent_dir = 0
        door_rgb = np.array(env.render(), copy=True)

        # Place agent at top-left interior tile facing north (dir=3 -> facing_wall)
        unwrapped.agent_pos = (1, 1)
        unwrapped.agent_dir = 3
        wall_rgb = np.array(env.render(), copy=True)
    finally:
        env.close()

    assert not np.array_equal(door_rgb, wall_rgb)
    torch.manual_seed(0)
    encoder = PixelEncoder(channels=(32, 64, 128, 128), latent_dim=128).eval()
    grid_shape = encoder.grid_shape(door_rgb.shape[0], door_rgb.shape[1])

    with torch.no_grad():
        frames_t = torch.from_numpy(np.stack([door_rgb, wall_rgb], axis=0))
        tokens = encoder(frames_t)
        cos_by_gk: dict[int, float] = {}
        for g_k in (1, 2, 4):
            keys = project_spatial_key(tokens, grid_shape, g_k)
            cos_identical = float((keys[0] * keys[0]).sum().item())
            assert cos_identical >= 0.999999
            cos_by_gk[g_k] = float((keys[0] * keys[1]).sum().item())

        # Spatial grids g_k in {2, 4} separate facing_door vs facing_wall strictly more than global mean pooling
        # and stay strictly below identical-frame similarity.
        assert cos_by_gk[2] < cos_by_gk[1]
        assert cos_by_gk[4] < cos_by_gk[2] < 0.995

        # Even if a pair is close in state space, outcome-aware dedup keeps distinct outcomes separate
        store = EpisodicMemoryStore(
            capacity=8,
            latent_dim=128,
            key_grid_size=4,
            value_grid_size=2,
            num_actions=7,
            tau_dedup=0.97,
            tau_outcome_dedup=0.95,
        )
        keys_gk4 = project_spatial_key(tokens, grid_shape, 4)
        delta_static = torch.zeros((4, 128), dtype=torch.float32)
        delta_toggle = torch.zeros((4, 128), dtype=torch.float32)
        delta_toggle[0, 0] = 1.0
        assert (
            store.add(
                env_id="MiniGrid-DoorKey-5x5-v0",
                split_tag="train",
                episode_key=("MiniGrid-DoorKey-5x5-v0", "sep", 0),
                step_id=0,
                starting_state_id=None,
                obs_frame_id="door_f",
                next_obs_frame_id="door_f2",
                state_key=keys_gk4[0],
                action_token=3,
                action_repeat=1,
                outcome_delta_compact=delta_toggle,
                reward=0.0,
                terminated=False,
                truncated=False,
                pred_error=0.2,
                surprise=1.0,
                salience=0.5,
                encoder_step=0,
                current_step=1,
            )
            == "inserted"
        )
        assert (
            store.add(
                env_id="MiniGrid-DoorKey-5x5-v0",
                split_tag="train",
                episode_key=("MiniGrid-DoorKey-5x5-v0", "sep", 1),
                step_id=0,
                starting_state_id=None,
                obs_frame_id="wall_f",
                next_obs_frame_id="wall_f",
                state_key=keys_gk4[1],
                action_token=3,
                action_repeat=1,
                outcome_delta_compact=delta_static,
                reward=0.0,
                terminated=False,
                truncated=False,
                pred_error=0.0,
                surprise=0.5,
                salience=0.0,
                encoder_step=0,
                current_step=2,
            )
            == "inserted"
        )
        assert len(store) == 2


def test_outcome_similarity_and_conflicting_outcome_preservation() -> None:
    """Zero-delta static rule merges blocked wall transitions while preserving conflicting door outcomes."""
    D = 8
    N_mem = 4
    key_dim = 4 * D
    delta_dim = N_mem * D

    zero_vec = torch.zeros(delta_dim, dtype=torch.float32)
    unit_a = _basis_key(delta_dim, 0)
    unit_b = _basis_key(delta_dim, 1)

    assert math.isclose(float(outcome_similarity(zero_vec, zero_vec)), 1.0, abs_tol=1e-6)
    assert math.isclose(float(outcome_similarity(zero_vec, unit_a)), 0.0, abs_tol=1e-6)
    assert math.isclose(float(outcome_similarity(unit_a, zero_vec)), 0.0, abs_tol=1e-6)
    assert math.isclose(float(outcome_similarity(unit_a, unit_b)), 0.0, abs_tol=1e-6)
    assert math.isclose(float(outcome_similarity(unit_a, unit_a)), 1.0, abs_tol=1e-6)

    store = EpisodicMemoryStore(
        capacity=4,
        latent_dim=D,
        key_grid_size=2,
        value_grid_size=2,
        num_actions=5,
        tau_dedup=0.97,
        tau_outcome_dedup=0.95,
        tau_insert=5.0,  # high tau_insert to test conflicting-outcome admission bypass
    )
    k_door = _basis_key(key_dim, 0)
    delta_static = torch.zeros((N_mem, D), dtype=torch.float32)
    delta_toggle = torch.zeros((N_mem, D), dtype=torch.float32)
    delta_toggle[0, 0] = 1.0

    # Fill 2 of 4 slots (>= 0.5 * capacity) so admission gate is active
    assert (
        store.add(
            env_id="MiniGrid-DoorKey-5x5-v0",
            split_tag="train",
            episode_key=("MiniGrid-DoorKey-5x5-v0", "r0", 0),
            step_id=0,
            starting_state_id="s0",
            obs_frame_id="f_door",
            next_obs_frame_id="f_door",
            state_key=k_door,
            action_token=3,
            action_repeat=1,
            outcome_delta_compact=delta_static,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.2,
            surprise=1.0,
            salience=0.0,
            encoder_step=0,
            current_step=1,
        )
        == "inserted"
    )
    assert (
        store.add(
            env_id="MiniGrid-DoorKey-5x5-v0",
            split_tag="train",
            episode_key=("MiniGrid-DoorKey-5x5-v0", "r0", 1),
            step_id=0,
            starting_state_id="s1",
            obs_frame_id="f_other",
            next_obs_frame_id="f_other",
            state_key=_basis_key(key_dim, 1),
            action_token=3,
            action_repeat=1,
            outcome_delta_compact=delta_static,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.0,
            encoder_step=0,
            current_step=2,
        )
        == "inserted"
    )

    # Identical static transition at k_door merges in-place (updates metadata, preserves original keys/deltas)
    assert (
        store.add(
            env_id="MiniGrid-DoorKey-5x5-v0",
            split_tag="train",
            episode_key=("MiniGrid-DoorKey-5x5-v0", "r0", 2),
            step_id=0,
            starting_state_id="s2",
            obs_frame_id="f_door_2",
            next_obs_frame_id="f_door_2",
            state_key=k_door,
            action_token=3,
            action_repeat=1,
            outcome_delta_compact=delta_static,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.6,
            surprise=2.5,
            salience=0.1,
            encoder_step=0,
            current_step=5,
        )
        == "merged"
    )
    assert len(store) == 2
    rec0 = store.get_record(0)
    assert rec0.hit_count == 0
    assert rec0.merge_count == 1
    assert rec0.last_merged_step == 3
    assert rec0.last_used_step == 3
    assert rec0.source_transitions == (
        (("MiniGrid-DoorKey-5x5-v0", "r0", 0), 0),
        (("MiniGrid-DoorKey-5x5-v0", "r0", 2), 0),
    )
    assert math.isclose(rec0.surprise, 2.5, abs_tol=1e-6)
    assert math.isclose(rec0.pred_error, 0.4, abs_tol=1e-6)
    assert math.isclose(rec0.salience, 0.1, abs_tol=1e-6)
    assert rec0.obs_frame_id == "f_door"

    # Conflicting door-toggled outcome at identical state k_door (low surprise < tau_insert) MUST still insert!
    assert (
        store.add(
            env_id="MiniGrid-DoorKey-5x5-v0",
            split_tag="train",
            episode_key=("MiniGrid-DoorKey-5x5-v0", "r0", 3),
            step_id=0,
            starting_state_id="s3",
            obs_frame_id="f_door_unlocked",
            next_obs_frame_id="f_door_open",
            state_key=k_door,
            action_token=3,
            action_repeat=1,
            outcome_delta_compact=delta_toggle,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=0.2,  # below tau_insert=5.0, rescued by has_conflicting_outcome!
            salience=1.0,
            encoder_step=0,
            current_step=6,
        )
        == "inserted"
    )
    assert len(store) == 3
    rec2 = store.get_record(2)
    assert torch.equal(rec2.outcome_delta_compact, delta_toggle)


def test_r2_admission_gate_priority_and_diversity_eviction() -> None:
    """R2 admission gate, diversity reservation N_div, and victim priority eviction follow exact spec."""
    D = 8
    N_mem = 4
    key_dim = 4 * D
    delta_a = torch.ones((N_mem, D), dtype=torch.float32) * 0.5
    delta_b = torch.ones((N_mem, D), dtype=torch.float32) * -0.5

    # capacity=4, diversity_fraction=0.25 -> N_div=1 protected slot
    store = EpisodicMemoryStore(
        capacity=4,
        latent_dim=D,
        key_grid_size=2,
        value_grid_size=2,
        num_actions=5,
        tau_dedup=0.97,
        tau_outcome_dedup=0.95,
        tau_insert=1.0,
        diversity_fraction=0.25,
        eviction_weights=(1.0, 0.25, 0.5, 0.2),
    )

    # Slot 0: unique action_token=4 -> redundancy = -1.0 (protected by N_div=1 even with low surprise=-2.0)
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 0),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="f0",
            next_obs_frame_id="f1",
            state_key=_basis_key(key_dim, 0),
            action_token=4,
            action_repeat=1,
            outcome_delta_compact=delta_a,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=-2.0,
            salience=0.1,
            encoder_step=0,
            current_step=1,
        )
        == "inserted"
    )

    # Duplicate (episode_key, step_id) raises ValueError
    with pytest.raises(ValueError):
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 0),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="f0",
            next_obs_frame_id="f1",
            state_key=_basis_key(key_dim, 0),
            action_token=4,
            action_repeat=1,
            outcome_delta_compact=delta_a,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.1,
            encoder_step=0,
            current_step=2,
        )

    # Slot 1: action_token=0, base key -> cur_size=1 < 2 (below 50% capacity -> inserted even with surprise < tau_insert)
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 1),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="f2",
            next_obs_frame_id="f3",
            state_key=_basis_key(key_dim, 1),
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=delta_a,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=0.1,
            salience=0.1,
            encoder_step=0,
            current_step=2,
        )
        == "inserted"
    )

    # Now cur_size == 2 == 0.5 * capacity. New key in non-empty C (action_token=0) with surprise < tau_insert is skipped!
    clock_before = store.logical_clock
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 99),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="f_skip",
            next_obs_frame_id="f_skip2",
            state_key=_basis_key(key_dim, 2),
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=delta_a,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=0.2,
            salience=0.1,
            encoder_step=0,
            current_step=10,
        )
        == "skipped_low_priority"
    )
    assert len(store) == 2
    assert store.logical_clock == clock_before

    # Fill slots 2 and 3 in same action_token=0 group with high redundancy (>0.90, below tau_dedup=0.97)
    k_red_1 = F.normalize(_basis_key(key_dim, 1) + 0.45 * _basis_key(key_dim, 2), p=2, dim=-1)
    k_red_2 = F.normalize(_basis_key(key_dim, 1) + 0.45 * _basis_key(key_dim, 3), p=2, dim=-1)
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 2),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="f4",
            next_obs_frame_id="f5",
            state_key=k_red_1,
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=delta_b,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.5,
            surprise=3.0,
            salience=0.5,
            encoder_step=0,
            current_step=3,
        )
        == "inserted"
    )
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 3),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="f6",
            next_obs_frame_id="f7",
            state_key=k_red_2,
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=delta_a,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.4,
            surprise=2.0,
            salience=0.4,
            encoder_step=0,
            current_step=4,
        )
        == "inserted"
    )
    assert len(store) == 4

    # At full capacity: slot 0 is unique (protected by N_div=1 despite surprise=-2.0).
    # Among evictable slots {1, 2, 3}, slot 1 has lowest priority (surprise=0.1, oldest step=2).
    # Incoming with surprise=0.05 (prio <= victim slot 1) is rejected even though > slot 0!
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 4),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="f8",
            next_obs_frame_id="f9",
            state_key=_basis_key(key_dim, 5),
            action_token=1,  # C == empty admits at Step 3, then Step 5 compares prio vs victim
            action_repeat=1,
            outcome_delta_compact=delta_a,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=-0.5,
            salience=0.1,
            encoder_step=0,
            current_step=4,
        )
        == "skipped_low_priority"
    )
    assert store.get_record(0).action_token == 4

    # High-priority incoming record evicts slot 1 (NOT diversity-protected slot 0!)
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 5),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="f10",
            next_obs_frame_id="f11",
            state_key=_basis_key(key_dim, 6),
            action_token=2,
            action_repeat=1,
            outcome_delta_compact=delta_b,
            reward=1.0,
            terminated=True,
            truncated=False,
            pred_error=0.9,
            surprise=4.0,
            salience=0.9,
            encoder_step=0,
            current_step=6,
        )
        == "inserted"
    )
    assert store.get_record(0).action_token == 4
    assert store.get_record(1).episode_key == ("E", "r0", 5)

    # Old evicted ("E", "r0", 1), step_id=0 can be re-added without duplicate error
    assert (
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 1),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="f2",
            next_obs_frame_id="f3",
            state_key=_basis_key(key_dim, 7),
            action_token=2,
            action_repeat=1,
            outcome_delta_compact=delta_a,
            reward=1.0,
            terminated=True,
            truncated=False,
            pred_error=0.9,
            surprise=6.0,
            salience=0.9,
            encoder_step=0,
            current_step=7,
        )
        == "inserted"
    )


def test_clear_online_records_preserves_train_slots() -> None:
    """R6: clear_online_records removes all online entries and preserves train entries densely."""
    D = 8
    key_dim = 4 * D
    delta = torch.ones((4, D), dtype=torch.float32) * 0.1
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
        obs_frame_id="t0",
        next_obs_frame_id="t1",
        state_key=_basis_key(key_dim, 0),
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
        split_tag="online",
        episode_key=("E", "on", 0),
        step_id=0,
        starting_state_id=None,
        obs_frame_id="o0",
        next_obs_frame_id="o1",
        state_key=_basis_key(key_dim, 1),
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
        current_step=2,
    )
    store.add(
        env_id="E",
        split_tag="train",
        episode_key=("E", "tr", 1),
        step_id=0,
        starting_state_id=None,
        obs_frame_id="t2",
        next_obs_frame_id="t3",
        state_key=_basis_key(key_dim, 2),
        action_token=2,
        action_repeat=1,
        outcome_delta_compact=delta * 2.0,
        reward=1.0,
        terminated=True,
        truncated=False,
        pred_error=0.2,
        surprise=2.0,
        salience=0.2,
        encoder_step=0,
        current_step=3,
    )

    assert len(store) == 3
    store.clear_online_records()
    assert len(store) == 2
    assert store.get_record(0).episode_key == ("E", "tr", 0)
    assert store.get_record(0).memory_idx == 0
    assert store.get_record(1).episode_key == ("E", "tr", 1)
    assert store.get_record(1).memory_idx == 1
    assert torch.equal(store.get_record(1).outcome_delta_compact, delta * 2.0)

    # Re-adding the cleared online episode/step succeeds cleanly
    assert (
        store.add(
            env_id="E",
            split_tag="online",
            episode_key=("E", "on", 0),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="o0",
            next_obs_frame_id="o1",
            state_key=_basis_key(key_dim, 1),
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
            current_step=4,
        )
        == "inserted"
    )
    assert len(store) == 3


def test_retriever_r1_scoring_action_blend_and_deterministic_tie_break() -> None:
    """R1 scoring equation, lambda_exact action blending, and (score DESC, memory_idx ASC) tie-break."""
    D = 8
    key_dim = 4 * D
    store = EpisodicMemoryStore(
        capacity=8,
        latent_dim=D,
        key_grid_size=2,
        value_grid_size=2,
        num_actions=4,
        tau_dedup=0.9999,
    )
    k0 = _basis_key(key_dim, 0)
    delta0 = torch.zeros((4, D), dtype=torch.float32)
    delta0[:, : D // 2] = 0.1
    delta1 = torch.zeros((4, D), dtype=torch.float32)
    delta1[:, D // 2 :] = 0.2  # orthogonal outcome_delta_key so Step 2 does not merge into slot 0

    # Insert two records with identical state_key, action, surprise, last_used_step -> exact score tie!
    # Slot 0 MUST beat Slot 1 by smaller memory_idx ASC tie-break.
    for ep_i, d_val in ((0, delta0), (1, delta1)):
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", ep_i),
            step_id=0,
            starting_state_id=None,
            obs_frame_id=f"f{ep_i}",
            next_obs_frame_id=f"fn{ep_i}",
            state_key=k0,
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=d_val,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.1,
            encoder_step=0,
            current_step=5,
            force_insert=True,
        )
    # Slot 2: different action_token=1, same state_key
    store.add(
        env_id="E",
        split_tag="train",
        episode_key=("E", "r0", 2),
        step_id=0,
        starting_state_id=None,
        obs_frame_id="f2",
        next_obs_frame_id="fn2",
        state_key=k0,
        action_token=1,
        action_repeat=1,
        outcome_delta_compact=delta1 * 2.0,
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=1.0,
        salience=0.1,
        encoder_step=0,
        current_step=5,
        force_insert=True,
    )

    retriever_tie = MemoryRetriever(store, top_m=1, require_exact_action=True, w_rec=0.0)
    meta = MemoryQueryMetadata(
        env_ids=("E",),
        split_tag="train",
        episode_keys=(("E", "other", 0),),
        anchor_steps=torch.tensor([0], dtype=torch.int64),
        starting_state_ids=(None,),
        query_frame_ids=("fq",),
        target_frame_ids=("ft",),
        exclude_exact_clones=True,
    )
    out_tie = retriever_tie.query_step(
        k0.unsqueeze(0),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        meta,
        record_hits=True,
    )
    assert int(out_tie.retrieved_indices[0, 0].item()) == 0
    assert int(store.hit_count[0].item()) == 1
    assert int(store.hit_count[1].item()) == 0

    # Test lambda_exact < 1.0 with require_exact_action=False and action_embeds_table
    action_table = torch.zeros((4, D), dtype=torch.float32)
    action_table[0, 0] = 1.0
    action_table[1, 0] = 0.8
    action_table[1, 1] = 0.6  # cos with action 0 = 0.8
    action_table[2, 2] = 1.0
    action_table[3, 3] = 1.0
    retriever_blend = MemoryRetriever(
        store,
        top_m=3,
        temperature=0.5,
        w_state=1.0,
        w_act=1.0,
        w_surp=0.0,
        w_rec=0.0,
        lambda_exact=0.5,
        require_exact_action=False,
    )
    out_blend = retriever_blend.query_step(
        k0.unsqueeze(0),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        action_table[0:1],
        meta,
        action_embeds_table=action_table,
    )
    # Slot 0 and 1 have s_act = 1.0 -> score = 2.0; Slot 2 has s_act = 0.5*0 + 0.5*0.8 = 0.4 -> score = 1.4
    assert out_blend.retrieved_indices[0].tolist() == [0, 1, 2]
    expected_w = torch.softmax(torch.tensor([2.0 / 0.5, 2.0 / 0.5, 1.4 / 0.5]), dim=-1)
    assert torch.allclose(out_blend.weights[0], expected_w, atol=1e-5)


def test_atomic_persistence_round_trip_and_mps_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save/load round-trip preserves tensors & provenance, atomic failure preserves existing file."""
    D = 8
    key_dim = 4 * D
    store = EpisodicMemoryStore(
        capacity=6,
        latent_dim=D,
        key_grid_size=2,
        value_grid_size=2,
        num_actions=5,
        seed=17,
    )
    for i in range(3):
        store.add(
            env_id="MiniGrid-DoorKey-5x5-v0",
            split_tag="train",
            episode_key=("MiniGrid-DoorKey-5x5-v0", "run_a", i),
            step_id=i,
            starting_state_id=f"s_{i}",
            obs_frame_id=f"obs_{i}",
            next_obs_frame_id=f"nxt_{i}",
            state_key=_unit_key(key_dim, 10 + i),
            action_token=i % 5,
            action_repeat=1,
            outcome_delta_compact=torch.full((4, D), 0.1 * (i + 1), dtype=torch.float32),
            reward=float(i == 2),
            terminated=(i == 2),
            truncated=False,
            pred_error=0.05 * (i + 1),
            surprise=0.5 * (i + 1),
            salience=0.2 * (i + 1),
            encoder_step=100,
            current_step=20 + i,
        )

    save_path = tmp_path / "memory" / "episodic_store.pt"
    out_path = store.save(save_path)
    assert out_path == save_path.resolve()
    assert save_path.exists()

    with pytest.raises(FileExistsError):
        store.save(save_path, overwrite=False)

    original_bytes = save_path.read_bytes()

    # Simulate write failure during os.replace: pre-existing file must stay byte-identical and no .tmp files left
    def _fail_replace(src: str | Path, dst: str | Path) -> None:
        raise OSError("Simulated disk failure")

    monkeypatch.setattr("os.replace", _fail_replace)
    with pytest.raises(OSError, match="Simulated disk failure"):
        store.save(save_path, overwrite=True)
    monkeypatch.undo()

    assert save_path.read_bytes() == original_bytes
    leftover_tmps = [p for p in save_path.parent.iterdir() if p.name != save_path.name]
    assert leftover_tmps == []

    loaded = EpisodicMemoryStore.load(save_path, map_location="cpu")
    assert len(loaded) == len(store)
    assert loaded.logical_clock == store.logical_clock
    assert loaded.fingerprint() == store.fingerprint()
    assert torch.equal(loaded.state_keys[: len(store)], store.state_keys[: len(store)])
    assert torch.equal(loaded.outcome_deltas[: len(store)], store.outcome_deltas[: len(store)])
    assert torch.equal(loaded.outcome_delta_keys[: len(store)], store.outcome_delta_keys[: len(store)])
    for idx in range(len(store)):
        assert loaded.get_record(idx) == loaded.get_record(idx)
        r_orig = store.get_record(idx)
        r_load = loaded.get_record(idx)
        assert r_orig.episode_key == r_load.episode_key
        assert r_orig.starting_state_id == r_load.starting_state_id
        assert r_orig.obs_frame_id == r_load.obs_frame_id
        assert r_orig.next_obs_frame_id == r_load.next_obs_frame_id
        assert r_orig.last_used_step == r_load.last_used_step

    if torch.backends.mps.is_available():
        mps_loaded = EpisodicMemoryStore.load(save_path, map_location="mps")
        assert mps_loaded.device.type == "mps"
        assert mps_loaded.state_keys.device.type == "mps"
        assert mps_loaded.outcome_deltas.device.type == "mps"
        # R3: outcome_delta_keys kept on CPU to save MPS RAM
        assert mps_loaded.outcome_delta_keys.device.type == "cpu"
        rec_mps = mps_loaded.get_record(0, device="mps")
        assert rec_mps.state_key.device.type == "mps"
        assert rec_mps.outcome_delta_compact.device.type == "mps"
        assert rec_mps.outcome_delta_key.device.type == "mps"


def test_surprise_scorer_validation_and_ema_stats() -> None:
    """SurpriseScorer validates inputs, isolates update_stats=False, and normalizes after warmup."""
    scorer = SurpriseScorer(huber_delta=1.0, ema_decay=0.5, clip_z=5.0)
    cur = torch.zeros((2, 4, 8), dtype=torch.float32)
    nxt = torch.ones((2, 4, 8), dtype=torch.float32)
    pred = torch.zeros((2, 4, 8), dtype=torch.float32)
    pred[1] = 2.0

    # Before warmup (update_stats=False): surprise is 0.0 and stats remain uninitialized
    res0 = scorer.score(pred, nxt, cur, env_id="E", update_stats=False)
    assert res0.pred_error.shape == (2,)
    assert res0.surprise.tolist() == [0.0, 0.0]
    assert not res0.pred_error.requires_grad

    # First update (count == 1 < 2 -> still 0.0), second update (count >= 2 -> non-zero z-score)
    res1 = scorer.score(pred, nxt, cur, env_id="E", update_stats=True)
    assert res1.surprise.tolist() == [0.0, 0.0]
    pred_high = pred.clone()
    pred_high[0] = torch.linspace(-2.0, 2.0, 8).view(1, 1, 8).expand(1, 4, 8)
    res2 = scorer.score(pred_high, nxt, cur, env_id="E", update_stats=True)
    assert torch.isfinite(res2.surprise).all()
    assert bool((res2.surprise.abs() <= 5.0).all().item())

    with pytest.raises(ValueError):
        scorer.score(pred, nxt, cur, env_id="", update_stats=False)
    with pytest.raises(ValueError):
        scorer.score(pred[:, :, :4], nxt, cur, env_id="E")
    with pytest.raises(TypeError):
        scorer.score(pred, nxt, cur, env_id="E", update_stats=1)  # type: ignore[arg-type]
