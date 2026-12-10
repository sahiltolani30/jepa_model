"""Tests for random-agent rollout, transition storage, and episode boundary safety."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from acwl.agents import RandomAgent
from acwl.contracts.types import ActionSpaceSpec, AgentObservation
from acwl.data import (
    EpisodeReplayStore,
    MaskedWindow,
    MaskedWindowBatch,
    RolloutCollector,
    compute_frame_id,
)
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


def _solid_frame(value: int, shape: tuple[int, int, int] = (4, 4, 3)) -> np.ndarray:
    return np.full(shape, value, dtype=np.uint8)


def test_window_indexing_uses_frame_id_continuity_and_cache_invalidation(tmp_path: Path) -> None:
    store = EpisodeReplayStore(tmp_path / "replay")
    f0 = _solid_frame(10)
    f1 = _solid_frame(20)
    f2_mismatch = _solid_frame(30)
    f3 = _solid_frame(40)

    store.add_transition(
        env_id="toy-v0",
        run_id="r1",
        episode_id=0,
        step_id=0,
        seed=1,
        obs_rgb=f0,
        next_obs_rgb=f1,
        action_native=0,
        action_token=0,
        action_repeat=1,
        reward=0.0,
        terminated=False,
        truncated=False,
    )
    # Discontinuous frame_id: cur.next_obs_frame_id (f1) != nxt.obs_frame_id (f2_mismatch)
    store.add_transition(
        env_id="toy-v0",
        run_id="r1",
        episode_id=0,
        step_id=1,
        seed=1,
        obs_rgb=f2_mismatch,
        next_obs_rgb=f3,
        action_native=1,
        action_token=1,
        action_repeat=1,
        reward=0.0,
        terminated=False,
        truncated=False,
    )

    starts = store.valid_window_starts(2)
    assert starts == []
    assert 2 in store._window_cache

    # Mutating returned list must not corrupt cached tuple
    starts.append(999)
    assert store.valid_window_starts(2) == []

    # Adding a valid contiguous transition must invalidate the window cache
    f4 = _solid_frame(50)
    store.add_transition(
        env_id="toy-v0",
        run_id="r1",
        episode_id=0,
        step_id=2,
        seed=1,
        obs_rgb=f3,
        next_obs_rgb=f4,
        action_native=0,
        action_token=0,
        action_repeat=1,
        reward=1.0,
        terminated=True,
        truncated=False,
    )
    assert 2 not in store._window_cache
    assert store.valid_window_starts(2) == [1]


def test_episode_isolation_by_env_and_run_id_and_collision_rejection(tmp_path: Path) -> None:
    store = EpisodeReplayStore(tmp_path / "replay")
    f0, f1, f2 = _solid_frame(1), _solid_frame(2), _solid_frame(3)

    # Same episode_id=0 and contiguous step_id=0 -> 1 across different run_ids must NOT form a window
    store.add_transition(
        env_id="env-a",
        run_id="run-1",
        episode_id=0,
        step_id=0,
        seed=0,
        obs_rgb=f0,
        next_obs_rgb=f1,
        action_native=0,
        action_token=0,
        action_repeat=1,
        reward=0.0,
        terminated=False,
        truncated=False,
    )
    store.add_transition(
        env_id="env-a",
        run_id="run-2",
        episode_id=0,
        step_id=1,
        seed=0,
        obs_rgb=f1,
        next_obs_rgb=f2,
        action_native=1,
        action_token=1,
        action_repeat=1,
        reward=1.0,
        terminated=True,
        truncated=False,
    )
    # Also same run_id & episode_id across different env_id must NOT form a window
    store.add_transition(
        env_id="env-b",
        run_id="run-2",
        episode_id=0,
        step_id=2,
        seed=0,
        obs_rgb=f2,
        next_obs_rgb=f0,
        action_native=0,
        action_token=0,
        action_repeat=1,
        reward=0.0,
        terminated=True,
        truncated=False,
    )

    assert store.valid_window_starts(2) == []

    # Ambiguous get_episode(0) raises ValueError
    with pytest.raises(ValueError, match="Ambiguous episode_id=0"):
        store.get_episode(0)
    with pytest.raises(ValueError, match="Ambiguous episode_id=0"):
        store.get_episode(0, env_id="env-a")

    ep_a_1 = store.get_episode(0, env_id="env-a", run_id="run-1")
    ep_a_2 = store.get_episode(0, env_id="env-a", run_id="run-2")
    ep_b_2 = store.get_episode(0, env_id="env-b", run_id="run-2")
    assert len(ep_a_1) == 1 and ep_a_1[0].step_id == 0
    assert len(ep_a_2) == 1 and ep_a_2[0].step_id == 1
    assert len(ep_b_2) == 1 and ep_b_2[0].step_id == 2

    # Duplicate (env_id, run_id, episode_id, step_id) must be rejected
    with pytest.raises(ValueError, match="Duplicate transition key"):
        store.add_transition(
            env_id="env-a",
            run_id="run-1",
            episode_id=0,
            step_id=0,
            seed=0,
            obs_rgb=f0,
            next_obs_rgb=f1,
            action_native=0,
            action_token=0,
            action_repeat=1,
            reward=0.0,
            terminated=False,
            truncated=False,
        )

    # Two default collector rollouts into the same store get distinct run_ids and don't collide
    adapter = ToyEnvAdapter(grid_size=4, max_steps=3)
    agent = RandomAgent(adapter.action_space_spec, seed=5)
    collector = RolloutCollector()
    col_store = EpisodeReplayStore(tmp_path / "collector_multi_run")
    try:
        collector.collect_episodes(adapter, agent, col_store, num_episodes=1, base_seed=0, save=False)
        collector.collect_episodes(adapter, agent, col_store, num_episodes=1, base_seed=1, save=False)
    finally:
        adapter.close()
    distinct_runs = {m["run_id"] for m in col_store.metadata_records}
    assert len(distinct_runs) == 2
    with pytest.raises(ValueError, match="Ambiguous episode_id=0"):
        col_store.get_episode(0)


def test_sharded_storage_lazy_load_and_bounded_lru_cache(tmp_path: Path) -> None:
    replay_dir = tmp_path / "sharded_replay"
    store = EpisodeReplayStore(replay_dir, shard_size=2, max_cached_frames=3)

    # 5 unique frames -> 3 shards (2 + 2 + 1)
    frames = [_solid_frame(i * 20) for i in range(5)]
    for step in range(4):
        store.add_transition(
            env_id="toy-v0",
            run_id="r0",
            episode_id=0,
            step_id=step,
            seed=7,
            obs_rgb=frames[step],
            next_obs_rgb=frames[step + 1],
            action_native=0,
            action_token=0,
            action_repeat=1,
            reward=0.0,
            terminated=(step == 3),
            truncated=False,
        )

    t_path, idx_path = store.save()
    assert t_path.exists()
    assert idx_path.exists()
    assert not store.frames_path.exists()

    index = json.loads(idx_path.read_text(encoding="utf-8"))
    assert len(index) == 5
    shard_files = sorted(p.name for p in store.frames_dir.glob("shard_*.npz"))
    assert shard_files == ["shard_00000.npz", "shard_00001.npz", "shard_00002.npz"]
    assert set(index.values()) == set(shard_files)

    # Lazy load must not populate the frame cache
    loaded = EpisodeReplayStore.load(replay_dir, shard_size=2, max_cached_frames=3)
    assert len(loaded) == 4
    assert loaded.cached_frame_count == 0

    # Access frames one by one and confirm cache stays bounded by max_cached_frames=3
    fids = [compute_frame_id(f) for f in frames]
    for fid in fids[:3]:
        arr = loaded.get_frame(fid)
        assert arr.flags.writeable is False
    assert loaded.cached_frame_count == 3

    # Touch fids[0] so fids[1] becomes least recently used, then fetch fids[3]
    loaded.get_frame(fids[0])
    loaded.get_frame(fids[3])
    assert loaded.cached_frame_count == 3
    assert fids[1] not in loaded._frame_cache
    assert set(loaded._frame_cache.keys()) == {fids[0], fids[2], fids[3]}

    # Accessing transitions also keeps cache bounded
    _ = loaded.get_window(0, 3)
    assert loaded.cached_frame_count <= 3


def test_incremental_save_does_not_rewrite_existing_shards(tmp_path: Path) -> None:
    replay_dir = tmp_path / "inc_replay"
    store = EpisodeReplayStore(replay_dir, shard_size=2)
    f0, f1, f2, f3 = [_solid_frame(i) for i in (11, 22, 33, 44)]

    store.add_transition(
        env_id="toy-v0",
        run_id="r1",
        episode_id=0,
        step_id=0,
        seed=0,
        obs_rgb=f0,
        next_obs_rgb=f1,
        action_native=0,
        action_token=0,
        action_repeat=1,
        reward=0.0,
        terminated=True,
        truncated=False,
    )
    store.save()

    shard0 = store.frames_dir / "shard_00000.npz"
    assert shard0.exists()
    shard0_bytes_before = shard0.read_bytes()
    shard0_mtime_before = shard0.stat().st_mtime_ns
    # Ensure filesystem timestamp can advance if file were rewritten
    os.utime(shard0, ns=(shard0_mtime_before, shard0_mtime_before - 1_000_000_000))
    shard0_mtime_pinned = shard0.stat().st_mtime_ns

    # Reload and append a new episode with new frames
    reloaded = EpisodeReplayStore.load(replay_dir, shard_size=2)
    reloaded.add_transition(
        env_id="toy-v0",
        run_id="r1",
        episode_id=1,
        step_id=0,
        seed=1,
        obs_rgb=f2,
        next_obs_rgb=f3,
        action_native=1,
        action_token=1,
        action_repeat=1,
        reward=1.0,
        terminated=True,
        truncated=False,
    )
    reloaded.save()

    # Existing shard_00000.npz was NOT rewritten; new frames landed in shard_00001.npz
    assert shard0.stat().st_mtime_ns == shard0_mtime_pinned
    assert shard0.read_bytes() == shard0_bytes_before
    shard1 = reloaded.frames_dir / "shard_00001.npz"
    assert shard1.exists()

    final = EpisodeReplayStore.load(replay_dir)
    assert len(final) == 2
    assert np.array_equal(final.get_transition(0).obs_rgb, f0)
    assert np.array_equal(final.get_transition(1).obs_rgb, f2)


def test_legacy_single_file_frames_npz_read_fallback(tmp_path: Path) -> None:
    replay_dir = tmp_path / "legacy_replay"
    replay_dir.mkdir(parents=True)
    f0, f1 = _solid_frame(5), _solid_frame(9)
    fid0, fid1 = compute_frame_id(f0), compute_frame_id(f1)

    np.savez_compressed(replay_dir / "frames.npz", **{fid0: f0, fid1: f1})
    meta = {
        "schema_version": "1.0.0",
        "preprocessing_version": "raw_rgb_uint8_v1",
        "env_id": "toy-v0",
        "run_id": "legacy",
        "episode_id": 0,
        "step_id": 0,
        "seed": 0,
        "obs_frame_id": fid0,
        "next_obs_frame_id": fid1,
        "obs_shape": [4, 4, 3],
        "obs_dtype": "uint8",
        "channel_order": "RGB",
        "action_native": 0,
        "action_token": 0,
        "action_repeat": 1,
        "reward": 0.5,
        "terminated": True,
        "truncated": False,
        "goal": None,
    }
    (replay_dir / "transitions.jsonl").write_text(json.dumps(meta) + "\n", encoding="utf-8")

    loaded = EpisodeReplayStore.load(replay_dir, max_cached_frames=2)
    assert loaded.cached_frame_count == 0
    rec = loaded.get_transition(0)
    assert np.array_equal(rec.obs_rgb, f0)
    assert np.array_equal(rec.next_obs_rgb, f1)
    assert loaded.cached_frame_count == 2


def test_masked_windows_for_short_and_variable_length_episodes(tmp_path: Path) -> None:
    store = EpisodeReplayStore(tmp_path / "masked_replay")

    # Episode 0: length 1 (shorter than window_size=4), terminated=True
    store.add_transition(
        env_id="toy-v0",
        run_id="r0",
        episode_id=0,
        step_id=0,
        seed=0,
        obs_rgb=_solid_frame(10),
        next_obs_rgb=_solid_frame(11),
        action_native=1,
        action_token=1,
        action_repeat=1,
        reward=2.5,
        terminated=True,
        truncated=False,
    )

    # Episode 1: length 2 (shorter than window_size=4), truncated=True on step 1
    ep1_frames = [_solid_frame(20), _solid_frame(21), _solid_frame(22)]
    for s in range(2):
        store.add_transition(
            env_id="toy-v0",
            run_id="r0",
            episode_id=1,
            step_id=s,
            seed=1,
            obs_rgb=ep1_frames[s],
            next_obs_rgb=ep1_frames[s + 1],
            action_native=2 + s,
            action_token=2 + s,
            action_repeat=1,
            reward=float(s + 1),
            terminated=False,
            truncated=(s == 1),
        )

    # Episode 2: length 5
    ep2_frames = [_solid_frame(30 + i) for i in range(6)]
    for s in range(5):
        store.add_transition(
            env_id="toy-v0",
            run_id="r0",
            episode_id=2,
            step_id=s,
            seed=2,
            obs_rgb=ep2_frames[s],
            next_obs_rgb=ep2_frames[s + 1],
            action_native=s % 3,
            action_token=s % 3,
            action_repeat=1,
            reward=0.25,
            terminated=(s == 4),
            truncated=False,
        )

    # Direct MaskedWindow checks
    w_ep0 = store.get_masked_window(0, window_size=4)
    assert isinstance(w_ep0, MaskedWindow)
    assert w_ep0.length == 1
    assert np.array_equal(w_ep0.valid_mask, np.array([True, False, False, False]))
    assert np.array_equal(w_ep0.obs_rgb[0], _solid_frame(10))
    assert np.all(w_ep0.obs_rgb[1:] == 0)
    assert np.all(w_ep0.next_obs_rgb[1:] == 0)
    assert np.all(w_ep0.action_tokens[1:] == 0)
    assert np.all(w_ep0.rewards[1:] == 0.0)
    assert bool(w_ep0.terminated[0]) is True and not np.any(w_ep0.terminated[1:])
    assert not np.any(w_ep0.truncated)

    w_ep1 = store.get_masked_window(1, window_size=4)
    assert w_ep1.length == 2
    assert np.array_equal(w_ep1.valid_mask, np.array([True, True, False, False]))
    assert bool(w_ep1.truncated[1]) is True and bool(w_ep1.truncated[2]) is False

    # Batch sampling across short and variable-length episodes
    rng = np.random.default_rng(123)
    batch = store.sample_masked_windows(window_size=4, batch_size=32, rng=rng)
    assert isinstance(batch, MaskedWindowBatch)
    assert batch.obs_rgb.shape == (32, 4, 4, 4, 3)
    assert batch.next_obs_rgb.shape == (32, 4, 4, 4, 3)
    assert batch.action_tokens.shape == (32, 4)
    assert batch.rewards.shape == (32, 4)
    assert batch.terminated.shape == (32, 4)
    assert batch.truncated.shape == (32, 4)
    assert batch.valid_mask.shape == (32, 4)
    assert batch.lengths.shape == (32,)
    assert batch.obs_rgb.dtype == np.uint8
    assert batch.action_tokens.dtype == np.int64
    assert batch.rewards.dtype == np.float32
    assert batch.valid_mask.dtype == bool

    # Every item must have contiguous True prefix matching lengths and zeroed padded tail
    assert len(set(batch.lengths.tolist())) > 1
    for b in range(32):
        length = int(batch.lengths[b])
        assert 1 <= length <= 4
        assert int(batch.valid_mask[b].sum()) == length
        assert np.all(batch.valid_mask[b, :length])
        assert not np.any(batch.valid_mask[b, length:])
        if length < 4:
            assert np.all(batch.obs_rgb[b, length:] == 0)
            assert np.all(batch.next_obs_rgb[b, length:] == 0)
            assert np.all(batch.action_tokens[b, length:] == 0)
            assert np.all(batch.rewards[b, length:] == 0.0)
            assert not np.any(batch.terminated[b, length:])
            assert not np.any(batch.truncated[b, length:])


def test_collector_records_actual_step_action_repeat(tmp_path: Path) -> None:
    class _EarlyEndRepeatAdapter:
        env_id = "early-repeat-v0"
        action_repeat = 4
        action_space_spec = ActionSpaceSpec(space_type="Discrete", n=2)

        def reset(self, *, seed: int | None = None, episode_id: int = 0) -> Any:
            obs = AgentObservation(
                rgb=_solid_frame(1),
                env_id=self.env_id,
                episode_id=episode_id,
                step_id=0,
            )
            return SimpleNamespace(observation=obs)

        def step(self, action_token: int) -> Any:
            obs = AgentObservation(
                rgb=_solid_frame(2),
                env_id=self.env_id,
                episode_id=0,
                step_id=1,
            )
            return SimpleNamespace(
                observation=obs,
                reward=1.0,
                terminated=True,
                truncated=False,
                episode_ended=True,
                action_repeat=2,
            )

    store = EpisodeReplayStore(tmp_path / "repeat_replay")
    adapter = _EarlyEndRepeatAdapter()
    agent = RandomAgent(adapter.action_space_spec, seed=0)
    collector = RolloutCollector()

    collector.collect_episodes(
        adapter,  # type: ignore[arg-type]
        agent,
        store,
        num_episodes=1,
        base_seed=0,
        run_id="repeat_run",
        save=True,
    )
    assert len(store) == 1
    assert store.get_transition(0).action_repeat == 2
