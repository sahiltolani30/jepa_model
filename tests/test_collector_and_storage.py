"""Tests for random-agent rollout, transition storage, and episode boundary safety."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from acwl.agents import RandomAgent
from acwl.data.collector import RolloutCollector
from acwl.data.storage import EpisodeReplayStore
from acwl.envs.toy_env import ToyEnvAdapter


def test_rollout_collector_and_replay_store_roundtrip_and_boundaries(tmp_path: Path) -> None:
    adapter = ToyEnvAdapter(grid_size=5, max_steps=6, collect_diagnostics=True)
    agent = RandomAgent(adapter.action_space_spec, seed=10)
    store = EpisodeReplayStore(tmp_path / "replay")
    collector = RolloutCollector()

    try:
        summaries = collector.collect_episodes(
            adapter, agent, store, num_episodes=3, base_seed=100, save=True
        )
    finally:
        adapter.close()

    assert len(summaries) == 3
    assert len(store) == sum(s.num_steps for s in summaries)

    loaded = EpisodeReplayStore.load(tmp_path / "replay")
    assert len(loaded) == len(store)
    for orig, restored in zip(store.records, loaded.records):
        assert orig.episode_id == restored.episode_id
        assert orig.step_id == restored.step_id
        assert orig.action_token == restored.action_token
        assert orig.terminated == restored.terminated
        assert orig.truncated == restored.truncated
        assert np.array_equal(orig.obs_rgb, restored.obs_rgb)
        assert np.array_equal(orig.next_obs_rgb, restored.next_obs_rgb)

    # Verify windows of length 3 never cross episode boundaries
    valid_starts = loaded.valid_window_starts(window_size=3)
    assert len(valid_starts) > 0
    for start in valid_starts:
        window = loaded.get_window(start, window_size=3)
        ep_ids = {t.episode_id for t in window}
        assert len(ep_ids) == 1
        assert not window[0].terminated and not window[0].truncated
        assert not window[1].terminated and not window[1].truncated

    # Find an index right before an episode boundary and verify get_window rejects crossing it
    boundary_indices = [
        idx
        for idx, rec in enumerate(loaded.records[:-1])
        if rec.episode_id != loaded.records[idx + 1].episode_id
    ]
    assert len(boundary_indices) == 2
    for b_idx in boundary_indices:
        with pytest.raises(ValueError, match="episode boundary"):
            loaded.get_window(b_idx, window_size=2)


def test_sample_windows_returns_valid_single_episode_windows(tmp_path: Path) -> None:
    adapter = ToyEnvAdapter(grid_size=5, max_steps=5)
    agent = RandomAgent(adapter.action_space_spec, seed=3)
    store = EpisodeReplayStore(tmp_path / "replay")
    collector = RolloutCollector()
    try:
        collector.collect_episodes(adapter, agent, store, num_episodes=2, base_seed=0, save=False)
    finally:
        adapter.close()

    rng = np.random.default_rng(77)
    batch = store.sample_windows(window_size=3, batch_size=8, rng=rng)
    assert len(batch) == 8
    for win in batch:
        assert len(win) == 3
        assert len({r.episode_id for r in win}) == 1
        assert [r.step_id for r in win] == [win[0].step_id, win[0].step_id + 1, win[0].step_id + 2]


class _AutoResetDummyEnv(gym.Env[np.ndarray, int]):
    """Env simulating Gymnasium autoreset where step() returns next-episode obs + info['final_observation']."""

    def __init__(self) -> None:
        super().__init__()
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(0, 255, shape=(4, 4, 3), dtype=np.uint8)
        self._episode = 0
        self._step = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self._step = 0
        return np.full((4, 4, 3), 10, dtype=np.uint8), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._step += 1
        if self._step == 2:
            pre_reset_final_obs = np.full((4, 4, 3), 99, dtype=np.uint8)
            next_episode_initial_obs = np.full((4, 4, 3), 200, dtype=np.uint8)
            self._episode += 1
            self._step = 0
            return (
                next_episode_initial_obs,
                0.5,
                False,
                True,
                {"final_observation": pre_reset_final_obs},
            )
        return np.full((4, 4, 3), 20, dtype=np.uint8), 0.0, False, False, {}


def test_autoreset_preserves_pre_reset_final_observation_on_truncation() -> None:
    adapter = ToyEnvAdapter(env=_AutoResetDummyEnv(), env_id="autoreset-dummy-v0")
    try:
        r0 = adapter.reset(seed=0, episode_id=0)
        assert int(r0.observation.rgb[0, 0, 0]) == 10
        s1 = adapter.step(0)
        assert int(s1.observation.rgb[0, 0, 0]) == 20
        assert not s1.episode_ended

        s2 = adapter.step(0)
        assert s2.truncated is True
        assert s2.terminated is False
        # Must capture pre-reset final observation (99), NOT autoreset's next-episode initial obs (200)
        assert int(s2.observation.rgb[0, 0, 0]) == 99
    finally:
        adapter.close()
