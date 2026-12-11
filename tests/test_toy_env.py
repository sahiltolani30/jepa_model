"""Unit and integration tests for DeterministicToyEnv, ToyEnvAdapter, and Gym wrapper."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from acwl.envs.base import LegacyGymCompatibilityWrapper
from acwl.envs.toy_env import DeterministicToyEnv, ToyEnvAdapter


def test_toy_adapter_lifecycle_and_termination_vs_truncation() -> None:
    adapter = ToyEnvAdapter(grid_size=5, max_steps=20, collect_diagnostics=True)
    try:
        with pytest.raises(RuntimeError, match="before reset"):
            adapter.step(0)

        reset_res = adapter.reset(seed=7, episode_id=0)
        assert reset_res.observation.rgb.shape == (40, 40, 3)
        assert reset_res.observation.rgb.dtype == np.uint8
        assert reset_res.observation.step_id == 0
        assert reset_res.diagnostics is not None

        # Reach (4, 4) from (0, 0) via right x4 (avoiding wall at (2, 2)) then down x4.
        actions = [1, 1, 1, 1, 2, 2, 2, 2]
        last_step = None
        for idx, act in enumerate(actions):
            last_step = adapter.step(act)
            assert last_step.observation.step_id == idx + 1
            if idx < len(actions) - 1:
                assert last_step.terminated is False
                assert last_step.truncated is False

        assert last_step is not None
        assert last_step.terminated is True
        assert last_step.truncated is False
        assert last_step.reward == pytest.approx(1.0)

        with pytest.raises(RuntimeError, match="already terminated or truncated"):
            adapter.step(0)

        # Now force time-limit truncation without reaching goal.
        adapter.reset(seed=7, episode_id=1)
        trunc_adapter = ToyEnvAdapter(grid_size=5, max_steps=3)
        try:
            trunc_adapter.reset(seed=7, episode_id=0)
            s1 = trunc_adapter.step(0)
            s2 = trunc_adapter.step(0)
            s3 = trunc_adapter.step(0)
            assert s1.truncated is False and s2.truncated is False
            assert s3.terminated is False
            assert s3.truncated is True
            assert s3.episode_ended is True
        finally:
            trunc_adapter.close()
    finally:
        adapter.close()


def test_toy_env_goal_on_exact_max_steps_is_terminated_not_truncated() -> None:
    adapter = ToyEnvAdapter(grid_size=5, max_steps=8)
    try:
        adapter.reset(seed=0)
        actions = [1, 1, 1, 1, 2, 2, 2, 2]
        for act in actions[:-1]:
            step_res = adapter.step(act)
            assert not step_res.episode_ended
        final_step = adapter.step(actions[-1])
        assert final_step.terminated is True
        assert final_step.truncated is False
    finally:
        adapter.close()


def test_toy_env_deterministic_replay() -> None:
    actions = [1, 2, 1, 0, 2, 2, 3, 1]
    a1 = ToyEnvAdapter(grid_size=5, max_steps=15, randomize_goal=True)
    a2 = ToyEnvAdapter(grid_size=5, max_steps=15, randomize_goal=True)
    try:
        r1 = a1.reset(seed=123, episode_id=0)
        r2 = a2.reset(seed=123, episode_id=0)
        assert np.array_equal(r1.observation.rgb, r2.observation.rgb)

        for act in actions:
            s1 = a1.step(act)
            s2 = a2.step(act)
            assert np.array_equal(s1.observation.rgb, s2.observation.rgb)
            assert s1.reward == s2.reward
            assert s1.terminated == s2.terminated
            assert s1.truncated == s2.truncated
            if s1.episode_ended:
                break
    finally:
        a1.close()
        a2.close()


def test_toy_adapter_action_repeat_accumulates_reward_and_stops_on_terminal() -> None:
    adapter = ToyEnvAdapter(grid_size=3, max_steps=10, action_repeat=3)
    try:
        adapter.reset(seed=0)
        # On 3x3 grid, wall is (1,1), goal is (2,2).
        # Going right x3 hits right boundary at (0, 2) on sub-step 2 and stays there on sub-step 3.
        s1 = adapter.step(1)
        assert s1.reward == pytest.approx(-0.03)
        assert s1.action_repeat == 3
        assert not s1.episode_ended
        # Going down from (0, 2) reaches goal (2, 2) on sub-step 2 of 3 -> actual action_repeat == 2.
        s2 = adapter.step(2)
        assert s2.reward == pytest.approx(0.99)
        assert s2.action_repeat == 2
        assert s2.terminated is True
        assert s2.truncated is False
    finally:
        adapter.close()


class _FakeLegacyFourTupleEnv:
    action_space = gym.spaces.Discrete(2)
    observation_space = gym.spaces.Box(0, 255, shape=(4, 4, 3), dtype=np.uint8)
    render_mode = "rgb_array"

    def __init__(self) -> None:
        self._step = 0
        self._seed = None

    def seed(self, seed: int) -> None:
        self._seed = seed

    def reset(self) -> np.ndarray:
        self._step = 0
        return np.zeros((4, 4, 3), dtype=np.uint8)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        self._step += 1
        obs = np.full((4, 4, 3), self._step, dtype=np.uint8)
        if action == 1:
            return obs, 1.0, True, {"TimeLimit.truncated": False}
        if self._step >= 2:
            return obs, 0.0, True, {"TimeLimit.truncated": True}
        return obs, 0.0, False, {}

    def render(self) -> np.ndarray:
        return np.zeros((4, 4, 3), dtype=np.uint8)


def test_legacy_gym_compatibility_wrapper_preserves_terminated_vs_truncated() -> None:
    wrapped = LegacyGymCompatibilityWrapper(_FakeLegacyFourTupleEnv())
    obs, info = wrapped.reset(seed=9)
    assert obs.shape == (4, 4, 3)
    assert info == {}

    _, r_term, term, trunc, _ = wrapped.step(1)
    assert r_term == 1.0
    assert term is True
    assert trunc is False

    wrapped.reset(seed=9)
    _, _, term1, trunc1, _ = wrapped.step(0)
    assert (term1, trunc1) == (False, False)
    _, _, term2, trunc2, _ = wrapped.step(0)
    assert (term2, trunc2) == (False, True)


class _DummyRenderModeEnv(gym.Env[np.ndarray, int]):
    def __init__(self, render_mode: str | None, *, explicit_attr: bool = False) -> None:
        super().__init__()
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(0, 255, shape=(4, 4, 3), dtype=np.uint8)
        if explicit_attr or render_mode is not None:
            self.render_mode = render_mode

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        return np.zeros((4, 4, 3), dtype=np.uint8), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return np.zeros((4, 4, 3), dtype=np.uint8), 0.0, False, False, {}

    def render(self) -> np.ndarray:
        return np.zeros((4, 4, 3), dtype=np.uint8)


def test_toy_adapter_rejects_conflicting_env_params_and_invalid_render_mode() -> None:
    injected = DeterministicToyEnv(grid_size=4, max_steps=10, cell_px=4)
    try:
        for bad_kwargs in [
            {"grid_size": 5},
            {"max_steps": 10},
            {"cell_px": 8},
            {"randomize_goal": False},
        ]:
            with pytest.raises(ValueError, match="explicit 'env'"):
                ToyEnvAdapter(env=injected, **bad_kwargs)  # type: ignore[arg-type]

        adapter = ToyEnvAdapter(env=injected)
        res = adapter.reset(seed=0)
        assert res.observation.rgb.shape == (16, 16, 3)
    finally:
        injected.close()

    bad_rm_env = _DummyRenderModeEnv(render_mode="human")
    with pytest.raises(ValueError, match="render_mode='rgb_array'"):
        ToyEnvAdapter(env=bad_rm_env)

    explicit_none_rm_env = _DummyRenderModeEnv(render_mode=None, explicit_attr=True)
    with pytest.raises(ValueError, match="render_mode='rgb_array'"):
        ToyEnvAdapter(env=explicit_none_rm_env)

    unset_rm_env = _DummyRenderModeEnv(render_mode=None)
    unset_adapter = ToyEnvAdapter(env=unset_rm_env)
    assert unset_adapter.reset(seed=0).observation.rgb.shape == (4, 4, 3)
    unset_adapter.close()
