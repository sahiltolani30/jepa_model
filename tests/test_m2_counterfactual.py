"""Tests for reproducible controlled counterfactual collection and balanced dataset splitting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from acwl.data.counterfactual import (
    CounterfactualSample,
    StartingStateSpec,
    build_counterfactual_batch_from_samples,
    classify_minigrid_state_bucket,
    collect_minigrid_counterfactual_dataset,
    compute_diagnostic_hash,
    discover_minigrid_starting_states,
    extract_minigrid_symbolic_state,
    load_counterfactual_index,
    replay_to_starting_state,
    train_val_starting_state_split,
    verify_starting_state_equivalence,
)
from acwl.data.storage import EpisodeReplayStore
from acwl.envs.minigrid_env import MiniGridPixelAdapter
from acwl.training.dataset import M2SequenceBatch, ReplaySequenceSampler


class _DriftWrapperEnv(gym.Wrapper[Any, Any, Any, Any]):
    """Test-only wrapper injecting controlled observation or symbolic drift on a target reset."""

    def __init__(
        self,
        env: gym.Env[Any, Any],
        *,
        drift_on_reset_call: int | None = None,
        drift_mode: str = "rgb",
    ) -> None:
        super().__init__(env)
        self.reset_calls = 0
        self.reset_seeds: list[int | None] = []
        self.drift_on_reset_call = drift_on_reset_call
        self.drift_mode = drift_mode

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        self.reset_calls += 1
        self.reset_seeds.append(seed)
        obs, info = self.env.reset(seed=seed, options=options)
        if (
            self.drift_on_reset_call is not None
            and self.reset_calls == self.drift_on_reset_call
            and self.drift_mode == "symbolic"
        ):
            # Perturb simulator orientation so symbolic state diverges from expected s_0.
            self.env.unwrapped.agent_dir = (int(self.env.unwrapped.agent_dir) + 1) % 4
        return obs, info

    def render(self) -> Any:
        frame = np.array(self.env.render(), copy=True)
        if (
            self.drift_on_reset_call is not None
            and self.reset_calls == self.drift_on_reset_call
            and self.drift_mode == "rgb"
        ):
            frame[0, 0, 0] = np.uint8((int(frame[0, 0, 0]) + 17) % 256)
        return frame


def test_verify_starting_state_equivalence_catches_rgb_and_diag_drift() -> None:
    """Direct equivalence assertion catches both pixel mismatch and diagnostic hash mismatch."""
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb_diff = rgb.copy()
    rgb_diff[3, 4, 1] = 255

    # Exact match passes cleanly.
    verify_starting_state_equivalence(
        starting_state_id="cf_state_0000",
        action=0,
        expected_rgb=rgb,
        actual_rgb=rgb.copy(),
        expected_diag_hash="abc123",
        actual_diag_hash="abc123",
    )

    with pytest.raises(RuntimeError, match="obs_rgb pixel mismatch"):
        verify_starting_state_equivalence(
            starting_state_id="cf_state_0000",
            action=1,
            expected_rgb=rgb,
            actual_rgb=rgb_diff,
            expected_diag_hash="abc123",
            actual_diag_hash="abc123",
        )

    with pytest.raises(RuntimeError, match="diagnostic state hash mismatch"):
        verify_starting_state_equivalence(
            starting_state_id="cf_state_0000",
            action=2,
            expected_rgb=rgb,
            actual_rgb=rgb.copy(),
            expected_diag_hash="abc123",
            actual_diag_hash="zzz999",
        )


@pytest.mark.parametrize("drift_mode", ["rgb", "symbolic"])
def test_collection_catches_simulated_drift_during_branch_replay(
    tmp_path: Path, drift_mode: str
) -> None:
    """collect_minigrid_counterfactual_dataset raises RuntimeError if a branch drifts from s_0."""
    # First discover one real spec cleanly without drift.
    specs = discover_minigrid_starting_states(
        num_states=1,
        base_seed=1000,
        max_steps=50,
        context_length=4,
        seed=7,
    )
    assert len(specs) == 1

    # On collection: call 1 is reference replay, call 2 is action=0, call 3 is action=1 (inject drift).
    def _drifting_factory() -> MiniGridPixelAdapter:
        base_env = gym.make("MiniGrid-DoorKey-5x5-v0", render_mode="rgb_array", max_steps=50)
        wrapped = _DriftWrapperEnv(base_env, drift_on_reset_call=3, drift_mode=drift_mode)
        return MiniGridPixelAdapter(
            env_id="MiniGrid-DoorKey-5x5-v0",
            collect_diagnostics=True,
            env=wrapped,
        )

    with pytest.raises(RuntimeError, match="Starting-state equivalence check failed"):
        collect_minigrid_counterfactual_dataset(
            tmp_path / f"drift_{drift_mode}",
            num_states=1,
            val_fraction=0.0,
            seed=7,
            context_length=4,
            horizon=4,
            specs=specs,
            adapter_factory=_drifting_factory,
        )


def test_counterfactual_actions_start_independently_and_never_chain(tmp_path: Path) -> None:
    """Every action branch resets and replays the exact prefix independently from s_0."""
    specs = discover_minigrid_starting_states(
        num_states=2,
        base_seed=1005,
        max_steps=60,
        context_length=4,
        seed=11,
    )
    assert len(specs) == 2

    created_envs: list[_DriftWrapperEnv] = []

    def _spy_factory() -> MiniGridPixelAdapter:
        base_env = gym.make("MiniGrid-DoorKey-5x5-v0", render_mode="rgb_array", max_steps=60)
        spy = _DriftWrapperEnv(base_env, drift_on_reset_call=None)
        created_envs.append(spy)
        return MiniGridPixelAdapter(
            env_id="MiniGrid-DoorKey-5x5-v0",
            collect_diagnostics=True,
            env=spy,
        )

    out_dir = tmp_path / "independent"
    result = collect_minigrid_counterfactual_dataset(
        out_dir,
        val_fraction=0.5,
        seed=11,
        context_length=4,
        horizon=4,
        specs=specs,
        adapter_factory=_spy_factory,
    )

    assert len(created_envs) == 1
    spy_env = created_envs[0]
    # 2 starting states * (1 reference replay + 7 independent action branches) = 16 resets.
    assert spy_env.reset_calls == 2 * (1 + 7)
    assert result.num_branches == 14

    store = EpisodeReplayStore.load(result.replay_dir)
    try:
        for group in result.groups:
            branch_actions = [s.action for s in group.samples]
            assert branch_actions == list(range(7))

            # Every branch episode starts at step_id=0 with identical prefix frames up to anchor_step_id.
            prefix_obs_ids_per_branch: list[list[str]] = []
            for sample in group.samples:
                ep = store.get_episode(sample.episode_id, env_id=sample.env_id, run_id=sample.run_id)
                assert ep[0].step_id == 0
                assert len(ep) >= sample.anchor_step_id + 1
                assert [t.action_token for t in ep[: sample.anchor_step_id]] == list(
                    group.prefix_actions
                )
                assert ep[sample.anchor_step_id].action_token == sample.action
                assert ep[sample.anchor_step_id].obs_frame_id == group.s0_obs_frame_id
                prefix_obs_ids_per_branch.append(
                    [t.obs_frame_id for t in ep[: sample.anchor_step_id + 1]]
                )

            first_prefix_ids = prefix_obs_ids_per_branch[0]
            for other_prefix_ids in prefix_obs_ids_per_branch[1:]:
                assert other_prefix_ids == first_prefix_ids
    finally:
        store.close()


def test_train_val_starting_state_split_strictly_disjoint_and_stratified(tmp_path: Path) -> None:
    """No starting_state_id or branch episode ever crosses between train and val splits."""
    specs = discover_minigrid_starting_states(
        num_states=14,
        base_seed=1020,
        max_steps=80,
        context_length=4,
        seed=23,
    )
    assert len(specs) == 14

    train_ids, val_ids = train_val_starting_state_split(
        specs, val_fraction=0.2, seed=23, stratify_by_bucket=True
    )
    assert not (set(train_ids) & set(val_ids))
    assert len(train_ids) + len(val_ids) == len(specs)
    assert len(val_ids) == 3

    result = collect_minigrid_counterfactual_dataset(
        tmp_path / "split_check",
        val_fraction=0.2,
        seed=23,
        context_length=4,
        horizon=4,
        specs=specs,
    )
    assert result.stats["starting_state_split_disjoint"] is True
    assert set(result.train_starting_state_ids).isdisjoint(set(result.val_starting_state_ids))
    assert set(result.train_episode_keys).isdisjoint(set(result.val_episode_keys))

    train_state_from_samples = {
        s.starting_state_id
        for g in result.groups
        for s in g.samples
        if s.episode_key in set(result.train_episode_keys)
    }
    val_state_from_samples = {
        s.starting_state_id
        for g in result.groups
        for s in g.samples
        if s.episode_key in set(result.val_episode_keys)
    }
    assert train_state_from_samples.isdisjoint(val_state_from_samples)

    # Verify standard ReplaySequenceSampler works cleanly on train and val episode_keys.
    store = EpisodeReplayStore.load(result.replay_dir)
    try:
        train_sampler = ReplaySequenceSampler(
            store,
            context_length=4,
            horizon=4,
            episode_keys=result.train_episode_keys,
        )
        val_sampler = ReplaySequenceSampler(
            store,
            context_length=4,
            horizon=4,
            episode_keys=result.val_episode_keys,
        )
        assert set(train_sampler.episode_keys).isdisjoint(set(val_sampler.episode_keys))
        t_batch = train_sampler.sample_batch(8, rng=0)
        v_batch = val_sampler.sample_batch(8, rng=0)
        assert isinstance(t_batch, M2SequenceBatch)
        assert isinstance(v_batch, M2SequenceBatch)
    finally:
        store.close()


def test_deterministic_reproducibility_and_dynamic_static_diversity(tmp_path: Path) -> None:
    """Same seed produces bit-identical counterfactual index, frames, and diverse real outcomes."""
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    res_a = collect_minigrid_counterfactual_dataset(
        out_a,
        num_states=14,
        val_fraction=0.2,
        seed=99,
        base_env_seed=1200,
        context_length=4,
        horizon=4,
    )
    res_b = collect_minigrid_counterfactual_dataset(
        out_b,
        num_states=14,
        val_fraction=0.2,
        seed=99,
        base_env_seed=1200,
        context_length=4,
        horizon=4,
    )

    idx_a = load_counterfactual_index(res_a.index_path)
    idx_b = load_counterfactual_index(res_b.index_path)
    assert idx_a == idx_b
    assert res_a.stats == res_b.stats

    # Real MiniGrid outcomes must naturally exhibit both static no-ops and distinguishable dynamic changes.
    assert res_a.stats["frame_changed_count"] > 0
    assert res_a.stats["frame_unchanged_count"] > 0
    assert res_a.stats["distinguishable_branch_count"] > 0
    assert res_a.stats["unique_outcome_branch_count"] > 0
    assert res_a.stats["mean_distinct_next_frames_per_state"] > 1.5

    # Verify M2SequenceBatch built from counterfactual index matches ReplaySequenceSampler anchors.
    samples = [CounterfactualSample.from_dict(item) for item in idx_a["samples"][:7]]
    store = EpisodeReplayStore.load(res_a.replay_dir)
    try:
        batch = build_counterfactual_batch_from_samples(store, samples)
        assert batch.context_obs.shape[0] == 7
        assert batch.context_obs.shape[1] == 4
        assert batch.target_obs.shape[1] == 4
        assert bool(batch.context_mask[:, -1].all().item())
        assert bool(batch.valid_mask[:, 0].all().item())
        # All 7 counterfactual branches in one group share identical s_0 context frames & context actions.
        for b_idx in range(1, 7):
            assert np.array_equal(batch.context_obs[b_idx].numpy(), batch.context_obs[0].numpy())
            assert np.array_equal(batch.context_actions[b_idx].numpy(), batch.context_actions[0].numpy())
        assert batch.rollout_actions[:, 0].tolist() == list(range(7))
    finally:
        store.close()
