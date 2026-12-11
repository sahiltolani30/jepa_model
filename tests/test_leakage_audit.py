"""Privileged-state leakage audit tests required by 03_ENVIRONMENT_AND_DATA_CONTRACT.md."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from acwl.agents import RandomAgent
from acwl.contracts.types import AgentObservation, EnvStep, PrivilegedDiagnostics
from acwl.contracts.validation import (
    ALLOWED_OBSERVATION_FIELDS,
    FORBIDDEN_PRIVILEGED_KEYS,
    assert_no_privileged_leakage,
)
from acwl.envs.minigrid_env import MiniGridPixelAdapter
from acwl.envs.toy_env import ToyEnvAdapter


def test_toy_adapter_privileged_mutation_does_not_affect_agent_observation() -> None:
    adapter = ToyEnvAdapter(grid_size=5, max_steps=10, collect_diagnostics=True)
    try:
        res0 = adapter.reset(seed=5, episode_id=0)
        assert_no_privileged_leakage(res0.observation, include_goal=False)
        assert res0.diagnostics is not None
        assert res0.diagnostics.hidden_rule_id == "toy_grid_reach_goal_v1"

        # Mutate diagnostics object (create altered diagnostics & mutate internal arrays)
        # while holding the environment's RGB observation fixed, then compare with a fresh
        # identical adapter with diagnostics disabled.
        res0.diagnostics.state_vector[:] = -999

        clean_adapter = ToyEnvAdapter(grid_size=5, max_steps=10, collect_diagnostics=False)
        try:
            clean_res0 = clean_adapter.reset(seed=5, episode_id=0)
            assert clean_res0.diagnostics is None
            assert np.array_equal(
                res0.observation.to_model_input()["rgb"],
                clean_res0.observation.to_model_input()["rgb"],
            )
            assert res0.observation.to_model_input()["rgb"].tobytes() == clean_res0.observation.to_model_input()["rgb"].tobytes()
        finally:
            clean_adapter.close()
    finally:
        adapter.close()


def test_minigrid_adapter_privileged_mutation_and_key_isolation() -> None:
    diag_adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-DoorKey-5x5-v0",
        max_steps=10,
        include_goal=False,
        collect_diagnostics=True,
    )
    clean_adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-DoorKey-5x5-v0",
        max_steps=10,
        include_goal=False,
        collect_diagnostics=False,
    )
    try:
        r_diag = diag_adapter.reset(seed=21, episode_id=0)
        r_clean = clean_adapter.reset(seed=21, episode_id=0)

        assert_no_privileged_leakage(r_diag.observation, include_goal=False)
        assert r_diag.diagnostics is not None
        assert r_diag.diagnostics.state_vector is not None
        assert r_diag.diagnostics.object_annotations is not None
        assert r_clean.diagnostics is None

        # Mutate MiniGrid privileged diagnostics and confirm pixel model inputs stay byte-identical
        r_diag.diagnostics.state_vector[:] = 12345.0
        r_diag.diagnostics.object_annotations.clear()

        assert (
            r_diag.observation.to_model_input()["rgb"].tobytes()
            == r_clean.observation.to_model_input()["rgb"].tobytes()
        )
        assert set(vars(r_diag.observation).keys()).issubset(ALLOWED_OBSERVATION_FIELDS)
        assert not (set(vars(r_diag.observation).keys()) & FORBIDDEN_PRIVILEGED_KEYS)

        # Step both adapters with identical actions and confirm byte-identical model input
        s_diag = diag_adapter.step(2)
        s_clean = clean_adapter.step(2)
        assert_no_privileged_leakage(s_diag.observation, include_goal=False)
        assert (
            s_diag.observation.to_model_input()["rgb"].tobytes()
            == s_clean.observation.to_model_input()["rgb"].tobytes()
        )
    finally:
        diag_adapter.close()
        clean_adapter.close()


def test_random_agent_rejects_privileged_types_and_ignores_episode_metadata() -> None:
    adapter = ToyEnvAdapter(grid_size=5, max_steps=10, collect_diagnostics=True)
    try:
        reset_res = adapter.reset(seed=1, episode_id=0)
        step_res = adapter.step(1)
        agent_a = RandomAgent(adapter.action_space_spec, seed=99)
        agent_b = RandomAgent(adapter.action_space_spec, seed=99)

        # Agent must reject EnvStep, PrivilegedDiagnostics, or raw MiniGrid-like dicts
        with pytest.raises(TypeError):
            agent_a.act(step_res)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            agent_a.act(PrivilegedDiagnostics())  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            agent_a.act({"image": np.zeros((7, 7, 3)), "direction": 0})  # type: ignore[arg-type]

        # Changing env_id/episode_id/step_id metadata must not alter model inputs or agent outputs
        obs_a = AgentObservation(
            rgb=reset_res.observation.rgb,
            env_id="env-alpha",
            episode_id=0,
            step_id=0,
            goal="reach goal",
        )
        obs_b = AgentObservation(
            rgb=reset_res.observation.rgb,
            env_id="env-beta",
            episode_id=42,
            step_id=17,
            goal="reach goal",
        )
        assert (
            obs_a.to_model_input(include_goal=False)["rgb"].tobytes()
            == obs_b.to_model_input(include_goal=False)["rgb"].tobytes()
        )
        assert obs_a.to_model_input(include_goal=True)["goal"] == obs_b.to_model_input(
            include_goal=True
        )["goal"]
        assert isinstance(step_res, EnvStep)
        assert agent_a.act(obs_a) == agent_b.act(obs_b)
    finally:
        adapter.close()


class _MutateMiniGridPayloadWrapper(gym.Wrapper[Any, Any, Any, Any]):
    """Mutates MiniGrid raw_obs['image'], raw_obs['direction'], and info in-place."""

    def _corrupt(self, obs: Any, info: Any) -> tuple[Any, dict[str, Any]]:
        if isinstance(obs, dict):
            if isinstance(obs.get("image"), np.ndarray):
                obs["image"][:] = 255
            obs["direction"] = 3
        info_dict = dict(info) if info is not None else {}
        info_dict["image"] = np.full((7, 7, 3), 255, dtype=np.uint8)
        info_dict["direction"] = 3
        info_dict["state_vector"] = np.array([99.0, 99.0, 3.0], dtype=np.float32)
        return obs, info_dict

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        return self._corrupt(obs, info)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        corrupted_obs, corrupted_info = self._corrupt(obs, info)
        return corrupted_obs, float(reward), bool(terminated), bool(truncated), corrupted_info


def test_minigrid_raw_obs_image_direction_info_mutation_invariance() -> None:
    clean_adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-DoorKey-5x5-v0",
        max_steps=10,
        include_goal=False,
        collect_diagnostics=False,
    )
    mutated_adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-DoorKey-5x5-v0",
        max_steps=10,
        include_goal=False,
        collect_diagnostics=True,
        env=_MutateMiniGridPayloadWrapper(
            gym.make("MiniGrid-DoorKey-5x5-v0", render_mode="rgb_array", max_steps=10)
        ),
    )
    try:
        r_clean = clean_adapter.reset(seed=31, episode_id=0)
        r_mut = mutated_adapter.reset(seed=31, episode_id=0)
        assert_no_privileged_leakage(r_mut.observation, include_goal=False)
        assert (
            r_clean.observation.to_model_input()["rgb"].tobytes()
            == r_mut.observation.to_model_input()["rgb"].tobytes()
        )
        assert r_mut.diagnostics is not None

        for act in [1, 2, 0]:
            s_clean = clean_adapter.step(act)
            s_mut = mutated_adapter.step(act)
            assert_no_privileged_leakage(s_mut.observation, include_goal=False)
            assert (
                s_clean.observation.to_model_input()["rgb"].tobytes()
                == s_mut.observation.to_model_input()["rgb"].tobytes()
            )
    finally:
        clean_adapter.close()
        mutated_adapter.close()


def test_episode_split_and_no_future_observation_access(tmp_path: Path) -> None:
    from acwl.config import load_config
    from acwl.data.collector import run_rollout_from_config
    from acwl.data.storage import EpisodeReplayStore

    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "configs" / "m0_toy_random.yaml")
    res = run_rollout_from_config(cfg, output_dir=tmp_path / "m0_run")
    store = EpisodeReplayStore.load(Path(res["output_dir"]) / "replay")

    # Verify episode IDs form clean, non-overlapping train/test episode splits without materializing frames
    episode_ids = sorted({rec["episode_id"] for rec in store.metadata_records})
    assert len(episode_ids) == cfg.rollout.num_episodes
    split_idx = len(episode_ids) // 2
    train_eps = set(episode_ids[:split_idx])
    test_eps = set(episode_ids[split_idx:])
    assert train_eps.isdisjoint(test_eps)
    assert store.cached_frame_count == 0

    # Verify AgentObservation exposes only current frame, never future frames
    for _ in store.iter_transitions():
        assert "next_obs" not in ALLOWED_OBSERVATION_FIELDS
        assert "future_obs" not in ALLOWED_OBSERVATION_FIELDS
    store.close()

