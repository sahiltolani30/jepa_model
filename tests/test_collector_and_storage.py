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
    EpisodeKey,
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
    assert (2, None, None, None, None, None, None, None) in store._window_cache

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
    assert (2, None, None, None, None, None, None, None) not in store._window_cache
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
    shard_files = sorted(p.name for p in store.frames_dir.glob("shard_*.bin"))
    assert shard_files == ["shard_00000.bin", "shard_00001.bin", "shard_00002.bin"]
    assert {entry["shard"] for entry in index.values()} == set(shard_files)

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
    loaded.close()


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

    shard0 = store.frames_dir / "shard_00000.bin"
    assert shard0.exists()
    shard0_bytes_before = shard0.read_bytes()
    shard0_mtime_before = shard0.stat().st_mtime_ns
    # Ensure filesystem timestamp can advance if file were rewritten
    os.utime(shard0, ns=(shard0_mtime_before, shard0_mtime_before - 1_000_000_000))
    shard0_mtime_pinned = shard0.stat().st_mtime_ns

    # Reload and append across multiple add/save cycles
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

    # Existing shard_00000.bin was NOT rewritten; new frames landed in shard_00001.bin
    assert shard0.stat().st_mtime_ns == shard0_mtime_pinned
    assert shard0.read_bytes() == shard0_bytes_before
    shard1 = reloaded.frames_dir / "shard_00001.bin"
    assert shard1.exists()
    shard1_bytes_before = shard1.read_bytes()

    # Third add/save cycle on the same loaded instance
    f4, f5 = _solid_frame(55), _solid_frame(66)
    reloaded.add_transition(
        env_id="toy-v0",
        run_id="r1",
        episode_id=2,
        step_id=0,
        seed=2,
        obs_rgb=f4,
        next_obs_rgb=f5,
        action_native=2,
        action_token=2,
        action_repeat=1,
        reward=0.5,
        terminated=True,
        truncated=False,
    )
    reloaded.save()
    assert shard0.read_bytes() == shard0_bytes_before
    assert shard1.read_bytes() == shard1_bytes_before
    assert (reloaded.frames_dir / "shard_00002.bin").exists()
    reloaded.close()

    final = EpisodeReplayStore.load(replay_dir)
    assert len(final) == 3
    assert np.array_equal(final.get_transition(0).obs_rgb, f0)
    assert np.array_equal(final.get_transition(1).obs_rgb, f2)
    assert np.array_equal(final.get_transition(2).obs_rgb, f4)
    final.close()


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

    # Saving after loading a legacy store must create a backup before migrating shards
    f2 = _solid_frame(15)
    loaded.add_transition(
        env_id="toy-v0",
        run_id="legacy",
        episode_id=1,
        step_id=0,
        seed=1,
        obs_rgb=f1,
        next_obs_rgb=f2,
        action_native=1,
        action_token=1,
        action_repeat=1,
        reward=0.0,
        terminated=True,
        truncated=False,
    )
    loaded.save(backup=True)
    loaded.close()
    backups = list((replay_dir / "backups").glob("legacy_migration_*"))
    assert len(backups) == 1
    assert (backups[0] / "frames.npz").exists()
    assert (backups[0] / "transitions.jsonl").exists()
    # Minor m2: root legacy frames.npz is unlinked once backed up and migrated
    assert not (replay_dir / "frames.npz").exists()
    reloaded = EpisodeReplayStore.load(replay_dir)
    assert len(reloaded) == 2
    assert np.array_equal(reloaded.get_transition(1).next_obs_rgb, f2)
    reloaded.close()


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
    store.close()


def test_save_to_existing_directory_without_load_safety_and_backups(tmp_path: Path) -> None:
    replay_dir = tmp_path / "safe_save_replay"
    f0, f1, f2, f3 = [_solid_frame(i) for i in (1, 2, 3, 4)]

    store1 = EpisodeReplayStore(replay_dir, shard_size=2)
    store1.add_transition(
        env_id="toy-v0",
        run_id="r0",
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
    store1.save()
    store1.close()

    # Creating a fresh store without load() and calling default save() must fail loudly
    store2 = EpisodeReplayStore(replay_dir, shard_size=2)
    store2.add_transition(
        env_id="toy-v0",
        run_id="r0",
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
    with pytest.raises(FileExistsError, match="already exists"):
        store2.save()

    # Original single record on disk must remain intact
    check_before = EpisodeReplayStore.load(replay_dir)
    assert len(check_before) == 1
    check_before.close()

    # Explicit mode="append" merges without colliding and preserves prior record
    store2.save(mode="append")
    store2.close()
    after_append = EpisodeReplayStore.load(replay_dir)
    assert len(after_append) == 2
    assert np.array_equal(after_append.get_transition(0).obs_rgb, f0)
    assert np.array_equal(after_append.get_transition(1).obs_rgb, f1)
    assert after_append.valid_window_starts(2) == [0]
    after_append.close()

    # Appending a colliding (env_id, run_id, episode_id, step_id) must fail before modifying disk
    store_collide = EpisodeReplayStore(replay_dir)
    store_collide.add_transition(
        env_id="toy-v0",
        run_id="r0",
        episode_id=0,
        step_id=1,
        seed=0,
        obs_rgb=f1,
        next_obs_rgb=f3,
        action_native=0,
        action_token=0,
        action_repeat=1,
        reward=0.0,
        terminated=True,
        truncated=False,
    )
    with pytest.raises(ValueError, match="duplicate transition key"):
        store_collide.save(mode="append")
    store_collide.close()

    # Explicit mode="overwrite" with backup=True preserves backup before overwriting
    store_overwrite = EpisodeReplayStore(replay_dir)
    store_overwrite.add_transition(
        env_id="toy-v0",
        run_id="r_new",
        episode_id=0,
        step_id=0,
        seed=9,
        obs_rgb=f2,
        next_obs_rgb=f3,
        action_native=2,
        action_token=2,
        action_repeat=1,
        reward=0.5,
        terminated=True,
        truncated=False,
    )
    store_overwrite.save(mode="overwrite", backup=True)
    store_overwrite.close()

    backups = list((replay_dir / "backups").glob("overwrite_*"))
    assert len(backups) == 1
    backed_up = EpisodeReplayStore.load(backups[0])
    assert len(backed_up) == 2
    backed_up.close()

    reloaded_new = EpisodeReplayStore.load(replay_dir)
    assert len(reloaded_new) == 1
    assert reloaded_new.get_transition(0).run_id == "r_new"
    reloaded_new.close()


def test_interleaved_multi_env_and_out_of_order_windowing_and_filters(tmp_path: Path) -> None:
    store = EpisodeReplayStore(tmp_path / "interleaved_replay")
    a_frames = [_solid_frame(10 + i) for i in range(4)]
    b_frames = [_solid_frame(50 + i) for i in range(3)]

    # Insert interleaved across env-a (run-1, ep 0 & ep 1), env-b (run-1, ep 0), and out-of-order step_ids!
    transitions = [
        ("env-a", "run-1", 0, 0, a_frames[0], a_frames[1], False, False, 0),
        ("env-b", "run-1", 0, 1, b_frames[1], b_frames[2], True, False, 1),   # ep B step 1 BEFORE step 0
        ("env-a", "run-2", 0, 0, a_frames[0], a_frames[2], True, False, 2),
        ("env-b", "run-1", 0, 0, b_frames[0], b_frames[1], False, False, 0),  # ep B step 0
        ("env-a", "run-1", 0, 2, a_frames[2], a_frames[3], True, False, 2),   # ep A step 2 BEFORE step 1
        ("env-a", "run-1", 0, 1, a_frames[1], a_frames[2], False, False, 1),  # ep A step 1
    ]
    for env_id, run_id, ep_id, step_id, obs, nxt, term, trunc, act in transitions:
        store.add_transition(
            env_id=env_id,
            run_id=run_id,
            episode_id=ep_id,
            step_id=step_id,
            seed=0,
            obs_rgb=obs,
            next_obs_rgb=nxt,
            action_native=act,
            action_token=act,
            action_repeat=1,
            reward=1.0 if term else 0.0,
            terminated=term,
            truncated=trunc,
        )

    # env-a/run-1/ep0 has 3 contiguous steps (indices 0, 5, 4); env-b/run-1/ep0 has 2 (indices 3, 1)
    assert sorted(store.valid_window_starts(3)) == [0]
    assert sorted(store.valid_window_starts(2)) == [0, 3, 5]
    assert store.valid_window_starts(2, env_id="env-a", run_id="run-1") == [0, 5]
    assert store.valid_window_starts(2, env_id="env-b") == [3]
    assert store.valid_window_starts(2, env_id="env-a", run_id="run-2") == []

    win_a3 = store.get_window(0, 3)
    assert [r.step_id for r in win_a3] == [0, 1, 2]
    assert all(r.env_id == "env-a" and r.run_id == "run-1" for r in win_a3)

    win_b2 = store.get_window(3, 2)
    assert [r.step_id for r in win_b2] == [0, 1]
    assert all(r.env_id == "env-b" for r in win_b2)

    masked_a = store.get_masked_window(0, 4)
    assert masked_a.length == 3
    assert masked_a.env_id == "env-a"
    assert masked_a.run_id == "run-1"
    assert masked_a.episode_id == 0
    assert np.array_equal(masked_a.step_ids, np.array([0, 1, 2, -1], dtype=np.int64))
    assert np.array_equal(masked_a.action_tokens, np.array([0, 1, 2, 0], dtype=np.int64))
    store.close()


def test_masked_window_metadata_mixed_resolutions_and_sampling_modes(tmp_path: Path) -> None:
    store = EpisodeReplayStore(tmp_path / "mixed_res_replay", storage_format="mmap")
    f4 = [_solid_frame(i, shape=(4, 4, 3)) for i in range(6)]
    f6 = [_solid_frame(100 + i, shape=(6, 6, 3)) for i in range(3)]

    # Long episode (len=5) on 4x4 with action_repeat=2 and goal
    for s in range(5):
        store.add_transition(
            env_id="env-4x4",
            run_id="r0",
            episode_id=0,
            step_id=s,
            seed=0,
            obs_rgb=f4[s],
            next_obs_rgb=f4[s + 1],
            action_native=s,
            action_token=s,
            action_repeat=2 if s < 4 else 1,
            reward=float(s),
            terminated=(s == 4),
            truncated=False,
            goal="reach goal",
        )
    # Short episode (len=2) on 4x4 with different goal
    for s in range(2):
        store.add_transition(
            env_id="env-4x4",
            run_id="r0",
            episode_id=1,
            step_id=s,
            seed=1,
            obs_rgb=f4[s],
            next_obs_rgb=f4[s + 1],
            action_native=s,
            action_token=s,
            action_repeat=3,
            reward=0.5,
            terminated=False,
            truncated=(s == 1),
            goal="short goal",
        )
    # Mixed 6x6 episode in another env
    for s in range(2):
        store.add_transition(
            env_id="env-6x6",
            run_id="r1",
            episode_id=0,
            step_id=s,
            seed=2,
            obs_rgb=f6[s],
            next_obs_rgb=f6[s + 1],
            action_native=0,
            action_token=0,
            action_repeat=1,
            reward=0.0,
            terminated=(s == 1),
            truncated=False,
            goal=None,
        )

    store.save()
    loaded = EpisodeReplayStore.load(tmp_path / "mixed_res_replay", storage_format="mmap")

    rng = np.random.default_rng(7)
    # Unfiltered sampling across mixed resolutions must fail loudly before stacking
    with pytest.raises(ValueError, match="Mixed observation resolutions"):
        loaded.sample_masked_windows(window_size=3, batch_size=4, rng=rng)
    with pytest.raises(ValueError, match="Mixed observation resolutions"):
        loaded.sample_windows(window_size=2, batch_size=4, rng=rng)

    # Filtered sampling by env_id succeeds and retains all metadata
    batch = loaded.sample_masked_windows(
        window_size=3,
        batch_size=20,
        rng=rng,
        env_id="env-4x4",
        sampling_mode="full_or_episode_start",
    )
    assert batch.obs_rgb.shape == (20, 3, 4, 4, 3)
    assert batch.action_repeats.shape == (20, 3)
    assert batch.step_ids.shape == (20, 3)
    assert batch.episode_ids.shape == (20,)
    assert len(batch.env_ids) == 20 and all(e == "env-4x4" for e in batch.env_ids)
    assert len(batch.run_ids) == 20 and all(r == "r0" for r in batch.run_ids)
    assert len(batch.goals) == 20
    assert len(batch.step_goals) == 20
    # In full_or_episode_start, ep0 produces only length=3 windows and ep1 produces length=2 (never length=1 tails!)
    assert set(batch.lengths.tolist()).issubset({2, 3})
    assert 1 not in set(batch.lengths.tolist())

    # episode_uniform also avoids length=1 tails
    batch_ep = loaded.sample_masked_windows(
        window_size=3,
        batch_size=30,
        rng=rng,
        env_id="env-4x4",
        sampling_mode="episode_uniform",
    )
    assert set(batch_ep.lengths.tolist()) == {2, 3}

    # Filter by obs_shape selects 6x6 cleanly
    batch_6x6 = loaded.sample_masked_windows(
        window_size=3,
        batch_size=4,
        rng=rng,
        obs_shape=(6, 6, 3),
    )
    assert batch_6x6.obs_rgb.shape == (4, 3, 6, 6, 3)
    assert all(e == "env-6x6" for e in batch_6x6.env_ids)
    assert all(int(x) == 2 for x in batch_6x6.lengths)

    # iter_transitions streams without populating full store cache beyond max_cached_frames
    streamed = list(loaded.iter_transitions(env_id="env-6x6"))
    assert len(streamed) == 2
    assert all(rec.env_id == "env-6x6" for rec in streamed)
    loaded.close()


def _add_linear_episode(
    store: EpisodeReplayStore,
    *,
    env_id: str = "toy-v0",
    run_id: str = "r0",
    episode_id: int,
    steps: list[int],
    frame_base: int,
    terminal_last: bool = True,
    truncated_last: bool = False,
) -> None:
    for pos, step_id in enumerate(steps):
        is_last = pos == len(steps) - 1
        store.add_transition(
            env_id=env_id,
            run_id=run_id,
            episode_id=episode_id,
            step_id=step_id,
            seed=episode_id,
            obs_rgb=_solid_frame(frame_base + step_id),
            next_obs_rgb=_solid_frame(frame_base + step_id + 1),
            action_native=step_id,
            action_token=step_id,
            action_repeat=1,
            reward=1.0 if is_last else 0.0,
            terminated=terminal_last and is_last,
            truncated=truncated_last and is_last,
        )


def test_crash_safe_initial_save_and_orphan_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Case 1: OSError during initial shard write rolls back prior shards and preserves _pending_frames
    d_shard = tmp_path / "init_shard_crash"
    s1 = EpisodeReplayStore(d_shard, shard_size=1)
    _add_linear_episode(s1, episode_id=0, steps=[0, 1], frame_base=10)
    assert len(s1._pending_frames) == 3

    real_replace = os.replace

    def fail_second_shard(src: Any, dst: Any) -> None:
        if Path(dst).name == "shard_00001.bin":
            raise OSError("simulated disk error on shard_00001")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_second_shard)
    with pytest.raises(OSError, match="shard_00001"):
        s1.save()
    monkeypatch.undo()

    # Rollback must clean up shard_00000.bin and keep _pending_frames intact
    assert not (d_shard / "frames" / "shard_00000.bin").exists()
    assert len(s1._pending_frames) == 3
    with pytest.raises(FileNotFoundError):
        EpisodeReplayStore.load(d_shard)

    # Retrying save() succeeds cleanly
    s1.save()
    s1.close()
    reloaded = EpisodeReplayStore.load(d_shard)
    assert len(reloaded) == 2
    reloaded.close()

    # Case 2: OSError on index.json during initial save rolls back shards and does not wedge dir
    d_idx = tmp_path / "init_index_crash"
    s2 = EpisodeReplayStore(d_idx, shard_size=2)
    _add_linear_episode(s2, episode_id=0, steps=[0], frame_base=30)

    def fail_index(src: Any, dst: Any) -> None:
        if Path(dst).name == "index.json":
            raise OSError("simulated crash on index.json")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_index)
    with pytest.raises(OSError, match="index.json"):
        s2.save()
    monkeypatch.undo()

    assert not (d_idx / "frames" / "shard_00000.bin").exists()
    assert len(s2._pending_frames) == 2
    s2.save()
    s2.close()
    loaded_idx = EpisodeReplayStore.load(d_idx)
    assert len(loaded_idx) == 1
    loaded_idx.close()

    # Case 2b: OSError on transitions.jsonl during initial save rolls back both index.json and shards
    d_tx = tmp_path / "init_tx_crash"
    s2b = EpisodeReplayStore(d_tx, shard_size=2)
    _add_linear_episode(s2b, episode_id=0, steps=[0], frame_base=40)

    def fail_init_tx(src: Any, dst: Any) -> None:
        if Path(dst).name == "transitions.jsonl":
            raise OSError("simulated crash on initial transitions.jsonl")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_init_tx)
    with pytest.raises(OSError, match="initial transitions.jsonl"):
        s2b.save()
    monkeypatch.undo()

    assert not (d_tx / "frames" / "index.json").exists()
    assert not (d_tx / "frames" / "shard_00000.bin").exists()
    assert len(s2b._pending_frames) == 2
    s2b.save()
    s2b.close()
    loaded_tx = EpisodeReplayStore.load(d_tx)
    assert len(loaded_tx) == 1
    loaded_tx.close()

    # Case 3: Prior external incomplete initial attempt leaving orphaned shards & stale .staging_*
    d_orphan = tmp_path / "orphan_dir"
    (d_orphan / "frames").mkdir(parents=True)
    (d_orphan / "frames" / "shard_00000.bin").write_bytes(b"orphaned-bytes")
    stale_staging = d_orphan / ".staging_stale123"
    stale_staging.mkdir()
    (stale_staging / "junk.txt").write_text("stale", encoding="utf-8")

    s3 = EpisodeReplayStore(d_orphan)
    _add_linear_episode(s3, episode_id=0, steps=[0], frame_base=50)
    # Must NOT raise FileExistsError / wedge; cleans orphaned shards and .staging_*
    s3.save()
    s3.close()
    assert not stale_staging.exists()
    loaded_orphan = EpisodeReplayStore.load(d_orphan)
    assert len(loaded_orphan) == 1
    assert np.array_equal(loaded_orphan.get_transition(0).obs_rgb, _solid_frame(50))
    loaded_orphan.close()


def test_crash_safe_append_and_overwrite_and_custom_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replay_dir = tmp_path / "crash_append_overwrite"
    s0 = EpisodeReplayStore(replay_dir, shard_size=2)
    _add_linear_episode(s0, episode_id=0, steps=[0], frame_base=10)
    s0.save()
    s0.close()

    # Case 1: Append OSError on transitions.jsonl rolls back new shard + restores index.json
    s_app = EpisodeReplayStore(replay_dir, shard_size=2)
    _add_linear_episode(s_app, episode_id=1, steps=[0], frame_base=30)
    real_replace = os.replace

    def fail_transitions(src: Any, dst: Any) -> None:
        if Path(dst).name == "transitions.jsonl":
            raise OSError("simulated crash on transitions.jsonl")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_transitions)
    with pytest.raises(OSError, match="transitions.jsonl"):
        s_app.save(mode="append")
    monkeypatch.undo()

    # Unreferenced shard_00001.bin must be rolled back; restart recovery sees pre-crash state
    assert not (replay_dir / "frames" / "shard_00001.bin").exists()
    recovered = EpisodeReplayStore.load(replay_dir)
    assert len(recovered) == 1
    assert recovered.get_transition(0).episode_id == 0
    recovered.close()

    # Retrying save() on s_app persists both episodes cleanly
    s_app.save(mode="append")
    s_app.close()
    after_retry = EpisodeReplayStore.load(replay_dir)
    assert len(after_retry) == 2

    # Case 2: Overwrite OSError during staged shard write keeps live dataset 100% intact
    def fail_staged_shard(src: Any, dst: Any) -> None:
        if "shard_" in Path(dst).name:
            raise OSError("simulated crash during staged shard write")
        real_replace(src, dst)

    s_ow_fail1 = EpisodeReplayStore(replay_dir)
    _add_linear_episode(s_ow_fail1, run_id="r_new", episode_id=0, steps=[0], frame_base=70)
    monkeypatch.setattr(os, "replace", fail_staged_shard)
    with pytest.raises(OSError, match="staged shard write"):
        s_ow_fail1.save(mode="overwrite", backup=True)
    monkeypatch.undo()
    s_ow_fail1.close()

    assert not list(replay_dir.glob(".staging_*"))
    assert not (replay_dir / "backups").exists()
    intact1 = EpisodeReplayStore.load(replay_dir)
    assert len(intact1) == 2
    intact1.close()

    # Case 3: Overwrite OSError mid-swap (after frames/ moved) restores live dataset cleanly
    s_ow_fail2 = EpisodeReplayStore(replay_dir)
    _add_linear_episode(s_ow_fail2, run_id="r_new", episode_id=0, steps=[0], frame_base=80)
    monkeypatch.setattr(os, "replace", fail_transitions)
    with pytest.raises(OSError, match="transitions.jsonl"):
        s_ow_fail2.save(mode="overwrite", backup=True)
    monkeypatch.undo()
    s_ow_fail2.close()

    assert not list(replay_dir.glob(".staging_*"))
    assert not list(replay_dir.glob(".rollback_*"))
    intact2 = EpisodeReplayStore.load(replay_dir)
    assert len(intact2) == 2
    assert np.array_equal(intact2.get_transition(0).obs_rgb, _solid_frame(10))

    # Case 4: Loaded-store save(mode="overwrite", backup=True) and backup=False cleanup
    _add_linear_episode(intact2, episode_id=2, steps=[0], frame_base=90)
    intact2.save(mode="overwrite", backup=True)
    intact2.close()
    ow_backups = list((replay_dir / "backups").glob("overwrite_*"))
    assert len(ow_backups) == 1
    old_bak = EpisodeReplayStore.load(ow_backups[0])
    assert len(old_bak) == 2
    old_bak.close()

    reloaded_ow = EpisodeReplayStore.load(replay_dir)
    assert len(reloaded_ow) == 3
    reloaded_ow.save(mode="overwrite", backup=False)
    reloaded_ow.close()
    assert not list(replay_dir.glob(".rollback_*"))
    assert not list(replay_dir.glob(".staging_*"))

    # Case 5 (Minor m1): Custom schema_path is stored and forwarded in _merge_disk_state_for_append
    default_schema = json.loads(
        (Path(__file__).resolve().parents[1] / "schemas" / "transition.schema.json").read_text(
            encoding="utf-8"
        )
    )
    default_schema["properties"]["run_id"]["const"] = "only_this_run"
    custom_schema_path = tmp_path / "custom_schema.json"
    custom_schema_path.write_text(json.dumps(default_schema), encoding="utf-8")

    schema_dir = tmp_path / "custom_schema_store"
    s_custom1 = EpisodeReplayStore(schema_dir, schema_path=custom_schema_path)
    _add_linear_episode(s_custom1, run_id="only_this_run", episode_id=0, steps=[0], frame_base=5)
    s_custom1.save()
    s_custom1.close()

    # Corrupt persisted record to violate custom schema while still matching default schema
    bad_meta = json.loads((schema_dir / "transitions.jsonl").read_text(encoding="utf-8"))
    bad_meta["run_id"] = "other_run"
    (schema_dir / "transitions.jsonl").write_text(json.dumps(bad_meta) + "\n", encoding="utf-8")

    s_custom2 = EpisodeReplayStore(schema_dir, schema_path=custom_schema_path)
    _add_linear_episode(s_custom2, run_id="only_this_run", episode_id=1, steps=[0], frame_base=15)
    # Without forwarding schema_path, load() inside _merge_disk_state_for_append would accept 'other_run'!
    with pytest.raises(Exception, match="only_this_run"):
        s_custom2.save(mode="append")
    s_custom2.close()
    after_retry.close()

    # Case 6: Appending to a legacy frames.npz store migrates, backs up, and unlinks frames.npz
    legacy_dir = tmp_path / "legacy_append_dir"
    legacy_dir.mkdir(parents=True)
    lf0, lf1, lf2 = _solid_frame(1), _solid_frame(2), _solid_frame(3)
    lfid0, lfid1 = compute_frame_id(lf0), compute_frame_id(lf1)
    np.savez_compressed(legacy_dir / "frames.npz", **{lfid0: lf0, lfid1: lf1})
    legacy_meta = {
        "schema_version": "1.0.0",
        "preprocessing_version": "raw_rgb_uint8_v1",
        "env_id": "toy-v0",
        "run_id": "legacy",
        "episode_id": 0,
        "step_id": 0,
        "seed": 0,
        "obs_frame_id": lfid0,
        "next_obs_frame_id": lfid1,
        "obs_shape": [4, 4, 3],
        "obs_dtype": "uint8",
        "channel_order": "RGB",
        "action_native": 0,
        "action_token": 0,
        "action_repeat": 1,
        "reward": 0.0,
        "terminated": True,
        "truncated": False,
        "goal": None,
    }
    (legacy_dir / "transitions.jsonl").write_text(json.dumps(legacy_meta) + "\n", encoding="utf-8")

    s_leg_app = EpisodeReplayStore(legacy_dir)
    s_leg_app.add_transition(
        env_id="toy-v0",
        run_id="legacy",
        episode_id=1,
        step_id=0,
        seed=1,
        obs_rgb=lf1,
        next_obs_rgb=lf2,
        action_native=1,
        action_token=1,
        action_repeat=1,
        reward=1.0,
        terminated=True,
        truncated=False,
    )
    s_leg_app.save(mode="append", backup=True)
    s_leg_app.close()
    assert not (legacy_dir / "frames.npz").exists()
    assert len(list((legacy_dir / "backups").glob("legacy_migration_*"))) == 1
    leg_loaded = EpisodeReplayStore.load(legacy_dir)
    assert len(leg_loaded) == 2
    leg_loaded.close()


def test_episode_split_filtering_and_canonical_insertion_order(tmp_path: Path) -> None:
    store_ab = EpisodeReplayStore(tmp_path / "order_ab")
    store_ba = EpisodeReplayStore(tmp_path / "order_ba")

    for ep in [0, 1, 2, 3, 4]:
        _add_linear_episode(store_ab, episode_id=ep, steps=[0, 1, 2, 3], frame_base=ep * 10)
    for ep in [4, 2, 0, 3, 1]:
        _add_linear_episode(store_ba, episode_id=ep, steps=[0, 1, 2, 3], frame_base=ep * 10)

    # Priority 4: Canonical ordering makes seeded sampling invariant to episode insertion order
    for mode in (
        "full_or_episode_start",
        "episode_uniform",
        "episode_uniform_all_starts",
        "uniform_transition",
    ):
        b_ab = store_ab.sample_masked_windows(
            window_size=3,
            batch_size=16,
            rng=np.random.default_rng(123),
            sampling_mode=mode,  # type: ignore[arg-type]
        )
        b_ba = store_ba.sample_masked_windows(
            window_size=3,
            batch_size=16,
            rng=np.random.default_rng(123),
            sampling_mode=mode,  # type: ignore[arg-type]
        )
        assert np.array_equal(b_ab.episode_ids, b_ba.episode_ids)
        assert np.array_equal(b_ab.step_ids, b_ba.step_ids)
        assert np.array_equal(b_ab.obs_rgb, b_ba.obs_rgb)
        assert np.array_equal(b_ab.action_tokens, b_ba.action_tokens)

    w_ab = store_ab.sample_windows(window_size=3, batch_size=10, rng=np.random.default_rng(99))
    w_ba = store_ba.sample_windows(window_size=3, batch_size=10, rng=np.random.default_rng(99))
    assert [(r.episode_id, r.step_id) for win in w_ab for r in win] == [
        (r.episode_id, r.step_id) for win in w_ba for r in win
    ]

    # Priority 2: Deterministic train/val episode split + episode_ids / exclude_episode_ids filtering
    train_ab, val_ab = store_ab.train_val_episode_split(val_fraction=0.2, seed=42)
    train_ba, val_ba = store_ba.train_val_episode_split(val_fraction=0.2, seed=42)
    assert train_ab == train_ba
    assert val_ab == val_ba
    assert len(val_ab) == 1
    assert len(train_ab) == 4
    assert set(train_ab).isdisjoint(set(val_ab))
    assert set(train_ab) | set(val_ab) == {0, 1, 2, 3, 4}

    train_batch = store_ab.sample_masked_windows(
        window_size=2,
        batch_size=24,
        rng=np.random.default_rng(7),
        episode_ids=train_ab,
    )
    val_batch = store_ab.sample_masked_windows(
        window_size=2,
        batch_size=12,
        rng=np.random.default_rng(7),
        episode_ids=val_ab,
    )
    assert set(train_batch.episode_ids.tolist()).issubset(set(train_ab))
    assert set(val_batch.episode_ids.tolist()) == set(val_ab)

    # exclude_episode_ids and cache isolation
    starts_train = store_ab.valid_window_starts(2, episode_ids=train_ab)
    starts_excl_val = store_ab.valid_window_starts(2, exclude_episode_ids=val_ab)
    assert starts_train == starts_excl_val
    assert len(starts_train) == 4 * 3
    assert len(store_ab.valid_window_starts(2, episode_ids=val_ab)) == 3
    assert {r.episode_id for r in store_ab.iter_transitions(episode_ids=val_ab)} == set(val_ab)
    assert {r.episode_id for r in store_ab.iter_transitions(exclude_episode_ids=val_ab)} == set(
        train_ab
    )

    # Validation rejects bool / non-int episode_ids and invalid split params
    with pytest.raises(TypeError):
        store_ab.valid_window_starts(2, episode_ids=[True])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        store_ab.iter_transitions(exclude_episode_ids=[np.bool_(False)])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        store_ab.sample_windows(2, 2, np.random.default_rng(0), episode_ids=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store_ab.train_val_episode_split(val_fraction=1.5)
    with pytest.raises(TypeError):
        store_ab.train_val_episode_split(seed=True)  # type: ignore[arg-type]

    store_ab.close()
    store_ba.close()


def test_gap_isolation_equal_episode_weight_and_terminal_coverage(tmp_path: Path) -> None:
    store = EpisodeReplayStore(tmp_path / "gaps_and_terminals")

    # Episode 0: length 6 with two missing-step_id gaps -> 3 contiguous chains: [0,1], [3,4], [6]
    _add_linear_episode(
        store,
        episode_id=0,
        steps=[0, 1],
        frame_base=0,
        terminal_last=False,
    )
    _add_linear_episode(
        store,
        episode_id=0,
        steps=[3, 4],
        frame_base=0,
        terminal_last=False,
    )
    _add_linear_episode(
        store,
        episode_id=0,
        steps=[6],
        frame_base=0,
        terminal_last=True,
    )
    # Episode 1: short unbroken episode (L=2 < W=3), truncated=True on step 1
    _add_linear_episode(
        store,
        episode_id=1,
        steps=[0, 1],
        frame_base=50,
        terminal_last=False,
        truncated_last=True,
    )
    # Episode 2: long unbroken episode (L=5 >= W=3), terminated=True on step 4
    _add_linear_episode(
        store,
        episode_id=2,
        steps=[0, 1, 2, 3, 4],
        frame_base=100,
        terminal_last=True,
    )

    # Gap isolation: valid_window_starts(3) only comes from ep2 ([0,1,2], [1,2,3], [2,3,4])
    assert len(store.valid_window_starts(3)) == 3
    for start in store.valid_window_starts(3):
        win = store.get_window(start, 3)
        assert all(r.episode_id == 2 for r in win)
        assert [r.step_id for r in win] == [win[0].step_id, win[0].step_id + 1, win[0].step_id + 2]

    # Gap isolation in get_masked_window: starting at ep0 step 0 stops at step 1 (length=2)
    ep0_idx0 = [
        i
        for i, m in enumerate(store.metadata_records)
        if m["episode_id"] == 0 and m["step_id"] == 0
    ][0]
    mw = store.get_masked_window(ep0_idx0, window_size=4)
    assert mw.length == 2
    assert np.array_equal(mw.step_ids, np.array([0, 1, -1, -1], dtype=np.int64))
    assert np.array_equal(mw.valid_mask, np.array([True, True, False, False]))

    # Priority 5: episode_uniform groups chains by logical episode so gapped ep0 gets ~1/3 weight
    rng = np.random.default_rng(2025)
    batch_ep_u = store.sample_masked_windows(
        window_size=3,
        batch_size=600,
        rng=rng,
        sampling_mode="episode_uniform",
    )
    ep_counts = {ep: int(np.sum(batch_ep_u.episode_ids == ep)) for ep in (0, 1, 2)}
    # Equal 1/3 (~200 each) instead of 3:1:3 (which would give ep0 ~257 and ep1 ~86)
    for ep, count in ep_counts.items():
        assert 150 <= count <= 250, f"Unexpected episode {ep} count {count}: {ep_counts}"

    # Terminal/truncated transitions at t=0:
    # In full_or_episode_start / episode_uniform, ep2 (L=5 >= W=3) never places terminal step 4 at t=0
    batch_full = store.sample_masked_windows(
        window_size=3,
        batch_size=200,
        rng=np.random.default_rng(11),
        episode_ids=[2],
        sampling_mode="full_or_episode_start",
    )
    assert not np.any(batch_full.terminated[:, 0])
    assert np.any(batch_full.terminated[:, 2])

    # In episode_uniform_all_starts, terminal/truncated steps DO appear at t=0 with valid_mask=[T, F, F]
    batch_all = store.sample_masked_windows(
        window_size=3,
        batch_size=600,
        rng=np.random.default_rng(12),
        sampling_mode="episode_uniform_all_starts",
    )
    ep_counts_all = {ep: int(np.sum(batch_all.episode_ids == ep)) for ep in (0, 1, 2)}
    for ep, count in ep_counts_all.items():
        assert 150 <= count <= 250, f"Unexpected episode {ep} count {count}: {ep_counts_all}"
    # Terminal step at t=0 has length=1 and valid_mask=[True, False, False]
    term_at_t0 = batch_all.terminated[:, 0]
    trunc_at_t0 = batch_all.truncated[:, 0]
    assert np.any(term_at_t0)
    assert np.any(trunc_at_t0)
    assert np.all(batch_all.lengths[term_at_t0 | trunc_at_t0] == 1)
    assert np.all(batch_all.valid_mask[term_at_t0 | trunc_at_t0, 0])
    assert not np.any(batch_all.valid_mask[term_at_t0 | trunc_at_t0, 1:])

    # uniform_transition also covers terminal & truncated transitions at t=0
    batch_unif = store.sample_masked_windows(
        window_size=3,
        batch_size=300,
        rng=np.random.default_rng(13),
        sampling_mode="uniform_transition",
    )
    assert np.any(batch_unif.terminated[:, 0])
    assert np.any(batch_unif.truncated[:, 0])
    store.close()


def test_single_and_multi_run_episode_key_splitting_and_filters(tmp_path: Path) -> None:
    # Single-run store: train_val_episode_split and train_val_episode_key_split agree
    single = EpisodeReplayStore(tmp_path / "single_run")
    for ep in range(5):
        _add_linear_episode(
            single,
            env_id="env_a",
            run_id="run-1",
            episode_id=ep,
            steps=[0, 1, 2],
            frame_base=ep * 10,
        )
    tr_ids, va_ids = single.train_val_episode_split(val_fraction=0.4, seed=7)
    tr_keys, va_keys = single.train_val_episode_key_split(val_fraction=0.4, seed=7)
    assert tr_keys == tuple(("env_a", "run-1", ep) for ep in tr_ids)
    assert va_keys == tuple(("env_a", "run-1", ep) for ep in va_ids)
    single.close()

    # Multi-run / multi-env store with overlapping episode_ids (0, 1, 2)
    store = EpisodeReplayStore(tmp_path / "multi_run")
    store_rev = EpisodeReplayStore(tmp_path / "multi_run_rev")
    specs: list[tuple[EpisodeKey, int]] = [
        (("env_a", "run-1", 0), 10),
        (("env_a", "run-1", 1), 20),
        (("env_a", "run-1", 2), 30),
        (("env_a", "run-2", 0), 40),
        (("env_a", "run-2", 1), 50),
        (("env_a", "run-2", 2), 60),
        (("env_b", "run-1", 0), 70),
        (("env_b", "run-1", 1), 80),
        (("env_b", "run-1", 2), 90),
    ]
    for (env_id, run_id, ep_id), fbase in specs:
        _add_linear_episode(
            store,
            env_id=env_id,
            run_id=run_id,
            episode_id=ep_id,
            steps=[0, 1, 2, 3],
            frame_base=fbase,
        )
    for (env_id, run_id, ep_id), fbase in reversed(specs):
        _add_linear_episode(
            store_rev,
            env_id=env_id,
            run_id=run_id,
            episode_id=ep_id,
            steps=[0, 1, 2, 3],
            frame_base=fbase,
        )

    # train_val_episode_split() must fail loudly on ambiguous multi-run / multi-env stores
    with pytest.raises(ValueError, match="train_val_episode_key_split"):
        store.train_val_episode_split(val_fraction=0.2, seed=0)
    with pytest.raises(ValueError, match="train_val_episode_key_split"):
        store.train_val_episode_split(val_fraction=0.2, seed=0, env_id="env_a")

    # Narrowing to a single (env_id, run_id) stream succeeds (and env_b has only run-1)
    tr_a1, va_a1 = store.train_val_episode_split(
        val_fraction=0.34, seed=11, env_id="env_a", run_id="run-1"
    )
    assert set(tr_a1) | set(va_a1) == {0, 1, 2}
    assert set(tr_a1).isdisjoint(set(va_a1))
    tr_b, va_b = store.train_val_episode_split(val_fraction=0.34, seed=11, env_id="env_b")
    assert set(tr_b) | set(va_b) == {0, 1, 2}

    # train_val_episode_key_split() keeps (env_a, run-1, ep) and (env_a, run-2, ep) distinct & deterministic
    train_keys, val_keys = store.train_val_episode_key_split(val_fraction=0.33, seed=42)
    train_keys_2, val_keys_2 = store.train_val_episode_key_split(val_fraction=0.33, seed=42)
    train_keys_rev, val_keys_rev = store_rev.train_val_episode_key_split(val_fraction=0.33, seed=42)
    assert (train_keys, val_keys) == (train_keys_2, val_keys_2) == (train_keys_rev, val_keys_rev)
    assert len(train_keys) == 6 and len(val_keys) == 3
    all_expected_keys = {k for k, _ in specs}
    assert set(train_keys).isdisjoint(set(val_keys))
    assert set(train_keys) | set(val_keys) == all_expected_keys

    # Confirm identical episode_ids from different runs can appear in opposite splits without colliding
    # Also explicitly test forced split where (env_a, run-1, 0) is train and (env_a, run-2, 0) is val
    explicit_val: tuple[EpisodeKey, ...] = (("env_a", "run-2", 0), ("env_b", "run-1", 1))
    explicit_train: tuple[EpisodeKey, ...] = tuple(sorted(all_expected_keys - set(explicit_val)))

    for tr_set, va_set in ((train_keys, val_keys), (explicit_train, explicit_val)):
        tr_win_batch = store.sample_masked_windows(
            window_size=2,
            batch_size=36,
            rng=np.random.default_rng(1),
            episode_keys=tr_set,
        )
        va_win_batch = store.sample_masked_windows(
            window_size=2,
            batch_size=36,
            rng=np.random.default_rng(2),
            episode_keys=va_set,
        )
        sampled_tr_keys = {
            (e, r, int(ep))
            for e, r, ep in zip(
                tr_win_batch.env_ids, tr_win_batch.run_ids, tr_win_batch.episode_ids.tolist()
            )
        }
        sampled_va_keys = {
            (e, r, int(ep))
            for e, r, ep in zip(
                va_win_batch.env_ids, va_win_batch.run_ids, va_win_batch.episode_ids.tolist()
            )
        }
        assert sampled_tr_keys.issubset(set(tr_set))
        assert sampled_va_keys.issubset(set(va_set))
        assert sampled_tr_keys.isdisjoint(sampled_va_keys)

        sw_tr = store.sample_windows(
            window_size=2,
            batch_size=24,
            rng=np.random.default_rng(3),
            episode_keys=tr_set,
        )
        sw_va = store.sample_windows(
            window_size=2,
            batch_size=24,
            rng=np.random.default_rng(4),
            episode_keys=va_set,
        )
        sw_tr_keys = {(rec.env_id, rec.run_id, rec.episode_id) for win in sw_tr for rec in win}
        sw_va_keys = {(rec.env_id, rec.run_id, rec.episode_id) for win in sw_va for rec in win}
        assert sw_tr_keys.issubset(set(tr_set))
        assert sw_va_keys.issubset(set(va_set))
        assert sw_tr_keys.isdisjoint(sw_va_keys)

        it_tr_keys = {
            (rec.env_id, rec.run_id, rec.episode_id)
            for rec in store.iter_transitions(episode_keys=tr_set)
        }
        it_va_keys = {
            (rec.env_id, rec.run_id, rec.episode_id)
            for rec in store.iter_transitions(episode_keys=va_set)
        }
        assert it_tr_keys == set(tr_set)
        assert it_va_keys == set(va_set)
        assert it_tr_keys.isdisjoint(it_va_keys)

        # exclude_episode_keys matches complementary include set
        assert store.valid_window_starts(2, episode_keys=tr_set) == store.valid_window_starts(
            2, exclude_episode_keys=va_set
        )
        assert {
            (rec.env_id, rec.run_id, rec.episode_id)
            for rec in store.iter_transitions(exclude_episode_keys=va_set)
        } == set(tr_set)

    # Validation of episode_keys / exclude_episode_keys rejects malformed items & bool episode_id
    for bad_keys in (
        "env_a",
        ("env_a", "run-1", 0),
        [("env_a", "run-1")],
        [(123, "run-1", 0)],
        [("env_a", 456, 0)],
        [("env_a", "run-1", True)],
        [("env_a", "run-1", np.bool_(False))],
        [("env_a", "run-1", 1.5)],
    ):
        with pytest.raises(TypeError):
            store.valid_window_starts(2, episode_keys=bad_keys)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            store.iter_transitions(exclude_episode_keys=bad_keys)  # type: ignore[arg-type]

    store.close()
    store_rev.close()


def test_minor_storage_validations_rollback_cleanup_and_sigkill_overwrite_recovery(
    tmp_path: Path,
) -> None:
    # 1. get_window rejects bool/np.bool_ and negative start indices
    store = EpisodeReplayStore(tmp_path / "minor_checks")
    _add_linear_episode(store, episode_id=0, steps=[0, 1, 2], frame_base=10)
    with pytest.raises(TypeError, match="start must be an integer"):
        store.get_window(True, 2)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="start must be an integer"):
        store.get_window(np.bool_(False), 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="start must be >= 0"):
        store.get_window(-1, 2)

    store.save()
    store.close()

    # 2. cleanup_staging() removes stale .rollback_* alongside .staging_* (and load() invokes it)
    replay_dir = tmp_path / "minor_checks"
    stale_staging = replay_dir / ".staging_abc"
    stale_rollback = replay_dir / ".rollback_def"
    stale_staging.mkdir()
    stale_rollback.mkdir()
    (stale_staging / "tmp.txt").write_text("x", encoding="utf-8")
    (stale_rollback / "old.txt").write_text("y", encoding="utf-8")

    reloaded = EpisodeReplayStore.load(replay_dir)
    assert not stale_staging.exists()
    assert not stale_rollback.exists()
    reloaded.close()

    stale_rollback2 = replay_dir / ".rollback_ghi"
    stale_rollback2.mkdir()
    removed = EpisodeReplayStore(replay_dir).cleanup_staging()
    assert stale_rollback2 in removed
    assert not stale_rollback2.exists()

    # 3. Simulated SIGKILL between frames/index.json and transitions.jsonl on initial save():
    # mode="error" raises FileExistsError rather than silently discarding partial artifacts,
    # while mode="overwrite" safely resets the uncommitted directory.
    sigkill_dir = tmp_path / "sigkill_initial"
    (sigkill_dir / "frames").mkdir(parents=True)
    (sigkill_dir / "frames" / "index.json").write_text("{}", encoding="utf-8")

    s_err = EpisodeReplayStore(sigkill_dir)
    _add_linear_episode(s_err, episode_id=0, steps=[0, 1], frame_base=20)
    with pytest.raises(FileExistsError, match="already exists"):
        s_err.save()
    s_err.save(mode="overwrite", backup=False)
    s_err.close()

    recovered = EpisodeReplayStore.load(sigkill_dir)
    assert len(recovered) == 2
    assert recovered.valid_window_starts(2) == [0]
    recovered.close()
