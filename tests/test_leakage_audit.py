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
from acwl.envs.base import CapturePreResetWrapper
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


def _assert_causal_prefix_invariance(
    adapter_factory: Any,
    *,
    seed: int,
    prefix_actions: list[int],
    suffix_actions_a: list[int],
    suffix_actions_b: list[int],
) -> None:
    """Verify observations 0..t are invariant to divergent actions after step t."""
    a = adapter_factory()
    b = adapter_factory()
    try:
        ra = a.reset(seed=seed, episode_id=0)
        rb = b.reset(seed=seed, episode_id=0)
        assert_no_privileged_leakage(ra.observation, include_goal=False)
        assert_no_privileged_leakage(rb.observation, include_goal=False)
        assert (
            ra.observation.to_model_input(include_goal=False)["rgb"].tobytes()
            == rb.observation.to_model_input(include_goal=False)["rgb"].tobytes()
        )

        for act in prefix_actions:
            sa = a.step(act)
            sb = b.step(act)
            assert_no_privileged_leakage(sa.observation, include_goal=False)
            assert_no_privileged_leakage(sb.observation, include_goal=False)
            assert (
                sa.observation.to_model_input(include_goal=False)["rgb"].tobytes()
                == sb.observation.to_model_input(include_goal=False)["rgb"].tobytes()
            )
            assert sa.reward == sb.reward
            assert sa.terminated == sb.terminated
            assert sa.truncated == sb.truncated

        diverged = False
        for act_a, act_b in zip(suffix_actions_a, suffix_actions_b, strict=True):
            sa = a.step(act_a)
            sb = b.step(act_b)
            assert_no_privileged_leakage(sa.observation, include_goal=False)
            assert_no_privileged_leakage(sb.observation, include_goal=False)
            if (
                sa.observation.to_model_input(include_goal=False)["rgb"].tobytes()
                != sb.observation.to_model_input(include_goal=False)["rgb"].tobytes()
            ):
                diverged = True
            if sa.episode_ended or sb.episode_ended:
                break
        assert diverged, "Divergent future actions must produce distinct observations"
    finally:
        a.close()
        b.close()


def test_episode_split_and_no_future_observation_access(tmp_path: Path) -> None:
    from acwl.config import load_config
    from acwl.data.collector import run_rollout_from_config
    from acwl.data.storage import EpisodeReplayStore

    # (a) Causal future-observation invariance on both Toy and MiniGrid adapters.
    _assert_causal_prefix_invariance(
        lambda: ToyEnvAdapter(grid_size=5, max_steps=15, include_goal=False),
        seed=17,
        prefix_actions=[1, 2, 1, 0],
        suffix_actions_a=[2, 2, 2],
        suffix_actions_b=[3, 0, 3],
    )
    _assert_causal_prefix_invariance(
        lambda: MiniGridPixelAdapter(
            env_id="MiniGrid-DoorKey-5x5-v0", max_steps=15, include_goal=False
        ),
        seed=17,
        prefix_actions=[1, 2, 0, 2],
        suffix_actions_a=[1, 2, 2],
        suffix_actions_b=[0, 2, 1],
    )

    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "configs" / "m0_toy_random.yaml")
    res = run_rollout_from_config(cfg, output_dir=tmp_path / "m0_run")
    store = EpisodeReplayStore.load(Path(res["output_dir"]) / "replay")

    # (b) Verify deterministic train/val episode split without materializing frames,
    # and enforce zero train/val overlap across sample_masked_windows, sample_windows, and iter_transitions.
    episode_ids = sorted({rec["episode_id"] for rec in store.metadata_records})
    assert len(episode_ids) == cfg.rollout.num_episodes
    train_eps, val_eps = store.train_val_episode_split(val_fraction=0.4, seed=42)
    assert len(train_eps) > 0 and len(val_eps) > 0
    assert set(train_eps).isdisjoint(set(val_eps))
    assert set(train_eps) | set(val_eps) == set(episode_ids)
    assert store.train_val_episode_split(val_fraction=0.4, seed=42) == (train_eps, val_eps)
    assert store.cached_frame_count == 0

    train_batch = store.sample_masked_windows(
        window_size=3,
        batch_size=12,
        rng=np.random.default_rng(0),
        episode_ids=train_eps,
    )
    val_batch = store.sample_masked_windows(
        window_size=3,
        batch_size=12,
        rng=np.random.default_rng(1),
        episode_ids=val_eps,
    )
    sampled_train_eps = {int(ep) for ep in train_batch.episode_ids.tolist()}
    sampled_val_eps = {int(ep) for ep in val_batch.episode_ids.tolist()}
    assert sampled_train_eps.issubset(set(train_eps))
    assert sampled_val_eps.issubset(set(val_eps))
    assert sampled_train_eps.isdisjoint(sampled_val_eps)

    train_wins = store.sample_windows(
        window_size=2,
        batch_size=8,
        rng=np.random.default_rng(2),
        episode_ids=train_eps,
    )
    val_wins = store.sample_windows(
        window_size=2,
        batch_size=8,
        rng=np.random.default_rng(3),
        episode_ids=val_eps,
    )
    assert all(rec.episode_id in train_eps for win in train_wins for rec in win)
    assert all(rec.episode_id in val_eps for win in val_wins for rec in win)

    # Verify streamed TransitionRecords reconstruct AgentObservations with only current frame (no future frames)
    streamed_train = list(store.iter_transitions(episode_ids=train_eps))
    streamed_val = list(store.iter_transitions(episode_ids=val_eps))
    assert all(rec.episode_id in train_eps for rec in streamed_train)
    assert all(rec.episode_id in val_eps for rec in streamed_val)
    assert len(streamed_train) + len(streamed_val) == len(store)

    streamed_count = 0
    saw_distinct_next_frame = False
    for rec in store.iter_transitions():
        streamed_count += 1
        obs = AgentObservation(
            rgb=rec.obs_rgb,
            env_id=rec.env_id,
            episode_id=rec.episode_id,
            step_id=rec.step_id,
            goal=rec.goal,
        )
        assert_no_privileged_leakage(obs, include_goal=False)
        model_in = obs.to_model_input(include_goal=False)
        assert set(model_in.keys()) == {"rgb"}
        assert model_in["rgb"].tobytes() == rec.obs_rgb.tobytes()
        assert "next_obs_rgb" not in vars(obs)
        assert "next_obs_frame_id" not in vars(obs)
        if rec.obs_frame_id != rec.next_obs_frame_id:
            saw_distinct_next_frame = True
            assert model_in["rgb"].tobytes() != rec.next_obs_rgb.tobytes()
    assert streamed_count == len(store)
    assert saw_distinct_next_frame
    store.close()


_MISSING = object()


class _LeakingOuterInfoAutoresetWrapper(gym.Wrapper[Any, Any, Any, Any]):
    """Simulates same-step autoreset where outer_info carries next-episode mission/goal."""

    def __init__(
        self,
        env: gym.Env[Any, Any],
        *,
        final_info_value: Any = _MISSING,
        use_rgb_final_obs: bool = False,
    ) -> None:
        super().__init__(env)
        self._final_info_value = final_info_value
        self._use_rgb_final_obs = use_rgb_final_obs

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        info_dict = dict(info) if info is not None else {}
        if terminated or truncated:
            final_rgb = info_dict.pop("final_rgb", None)
            if final_rgb is None:
                frame = self.env.render()
                if isinstance(frame, np.ndarray):
                    final_rgb = np.ascontiguousarray(frame.copy())
            reset_obs, reset_info = self.env.reset()
            out_info = dict(reset_info) if reset_info is not None else {}
            out_info["mission"] = "LEAKED_NEXT_EPISODE_MISSION"
            out_info["goal"] = "LEAKED_NEXT_EPISODE_GOAL"
            out_info["final_observation"] = final_rgb if self._use_rgb_final_obs else None
            if self._final_info_value is not _MISSING:
                out_info["final_info"] = self._final_info_value
            if final_rgb is not None:
                out_info["final_rgb"] = final_rgb
            return reset_obs, float(reward), bool(terminated), bool(truncated), out_info
        return obs, float(reward), bool(terminated), bool(truncated), info_dict


def test_autoreset_with_include_goal_never_leaks_next_episode_mission() -> None:
    # (a) final_info=None, missing, or non-dict must never leak outer_info['mission'] / ['goal'].
    for final_info_val in (None, _MISSING, "bad"):
        adapter = MiniGridPixelAdapter(
            env_id="MiniGrid-Empty-5x5-v0",
            include_goal=True,
            env=_LeakingOuterInfoAutoresetWrapper(
                CapturePreResetWrapper(
                    gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array", max_steps=2)
                ),
                final_info_value=final_info_val,
                use_rgb_final_obs=False,
            ),
        )
        try:
            r0 = adapter.reset(seed=0, episode_id=0)
            initial_goal = r0.observation.goal
            assert isinstance(initial_goal, str) and initial_goal
            adapter.step(1)
            s_final = adapter.step(1)
            assert s_final.truncated is True
            assert_no_privileged_leakage(s_final.observation, include_goal=True)
            assert s_final.observation.goal == initial_goal
            assert s_final.observation.to_model_input(include_goal=True)["goal"] == initial_goal
            assert "LEAKED_NEXT_EPISODE" not in (s_final.observation.goal or "")
        finally:
            adapter.close()

    # (b) RGB np.ndarray final_observation without 'mission' preserves _current_goal.
    rgb_adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-Empty-5x5-v0",
        include_goal=True,
        env=_LeakingOuterInfoAutoresetWrapper(
            CapturePreResetWrapper(
                gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array", max_steps=2)
            ),
            final_info_value=None,
            use_rgb_final_obs=True,
        ),
    )
    try:
        r0 = rgb_adapter.reset(seed=0, episode_id=0)
        initial_goal = r0.observation.goal
        assert isinstance(initial_goal, str) and initial_goal
        rgb_adapter.step(1)
        s_final = rgb_adapter.step(1)
        assert s_final.truncated is True
        assert_no_privileged_leakage(s_final.observation, include_goal=True)
        assert s_final.observation.goal == initial_goal
    finally:
        rgb_adapter.close()

    # (c) Legitimate final_info={'mission': 'pre-reset mission'} is preserved without leaking outer_info.
    legit_adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-Empty-5x5-v0",
        include_goal=True,
        env=_LeakingOuterInfoAutoresetWrapper(
            CapturePreResetWrapper(
                gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array", max_steps=2)
            ),
            final_info_value={"mission": "pre-reset mission"},
            use_rgb_final_obs=False,
        ),
    )
    try:
        legit_adapter.reset(seed=0, episode_id=0)
        legit_adapter.step(1)
        s_final = legit_adapter.step(1)
        assert s_final.truncated is True
        assert_no_privileged_leakage(s_final.observation, include_goal=True)
        assert s_final.observation.goal == "pre-reset mission"
    finally:
        legit_adapter.close()

    # With include_goal=False, goal must stay None despite final_info and outer_info missions.
    no_goal_adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-Empty-5x5-v0",
        include_goal=False,
        env=_LeakingOuterInfoAutoresetWrapper(
            CapturePreResetWrapper(
                gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array", max_steps=2)
            ),
            final_info_value={"mission": "pre-reset mission"},
            use_rgb_final_obs=False,
        ),
    )
    try:
        no_goal_adapter.reset(seed=0, episode_id=0)
        no_goal_adapter.step(1)
        s_final = no_goal_adapter.step(1)
        assert s_final.truncated is True
        assert_no_privileged_leakage(s_final.observation, include_goal=False)
        assert s_final.observation.goal is None
    finally:
        no_goal_adapter.close()

