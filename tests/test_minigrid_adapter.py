"""Integration and unit tests for the pixel-only MiniGrid adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from acwl.config import EnvConfig, ExperimentConfig, RolloutConfig
from acwl.data.collector import run_rollout_from_config
from acwl.data.storage import EpisodeReplayStore
from acwl.envs.minigrid_env import MiniGridPixelAdapter


def test_minigrid_pixel_adapter_rgb_and_runtime_action_mapping() -> None:
    adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-DoorKey-5x5-v0",
        max_steps=10,
        include_goal=False,
        collect_diagnostics=True,
    )
    try:
        # Action space queried from environment at runtime
        assert adapter.action_space_spec.space_type == "Discrete"
        assert adapter.action_space_spec.n == int(adapter._env.action_space.n)
        assert "forward" in adapter.action_space_spec.action_names

        reset_res = adapter.reset(seed=42, episode_id=0)
        obs0 = reset_res.observation
        assert obs0.rgb.ndim == 3 and obs0.rgb.shape[2] == 3
        assert obs0.rgb.dtype == np.uint8
        assert obs0.channel_order == "RGB"
        assert obs0.goal is None
        assert reset_res.diagnostics is not None
        assert reset_res.diagnostics.state_vector is not None

        # Turn right (action 1) and verify rendered RGB changes
        right_token = adapter.action_space_spec.action_names.index("right")
        step1 = adapter.step(right_token)
        assert step1.observation.rgb.shape == obs0.rgb.shape
        assert not np.array_equal(obs0.rgb, step1.observation.rgb)
        assert step1.observation.goal is None

        # Step until truncation at max_steps=10
        last_step = step1
        while not last_step.episode_ended:
            last_step = adapter.step(right_token)

        assert last_step.observation.step_id == 10
        assert last_step.truncated is True
        assert last_step.terminated is False

        with pytest.raises(RuntimeError, match="already terminated or truncated"):
            adapter.step(right_token)
    finally:
        adapter.close()


def test_minigrid_goal_is_only_present_when_explicitly_enabled() -> None:
    adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-DoorKey-5x5-v0",
        max_steps=5,
        include_goal=True,
        collect_diagnostics=False,
    )
    try:
        reset_res = adapter.reset(seed=11)
        assert isinstance(reset_res.observation.goal, str)
        assert len(reset_res.observation.goal) > 0
        assert reset_res.diagnostics is None
    finally:
        adapter.close()


class _ReducedActionWrapper(gym.ActionWrapper[Any, int]):
    """Test wrapper shrinking MiniGrid action_space to verify no hardcoded 7-action assumption."""

    def __init__(self, env: gym.Env[Any, int]) -> None:
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(3)

    def action(self, action: int) -> int:
        return int(action)


def test_minigrid_adapter_queries_wrapped_action_space_dynamically() -> None:
    base_env = gym.make("MiniGrid-DoorKey-5x5-v0", render_mode="rgb_array")
    wrapped = _ReducedActionWrapper(base_env)
    # Bypass MiniGridPixelAdapter.__init__ gym.make by injecting wrapped env via subclass helper
    adapter = object.__new__(MiniGridPixelAdapter)
    from acwl.envs.base import GymnasiumPixelAdapter

    GymnasiumPixelAdapter.__init__(
        adapter,
        wrapped,
        env_id="MiniGrid-DoorKey-5x5-v0-reduced",
        include_goal=False,
        collect_diagnostics=False,
        action_repeat=1,
    )
    try:
        assert adapter.action_space_spec.n == 3
        with pytest.raises(ValueError, match="out of valid range"):
            adapter.action_space_spec.to_native(3)
        res = adapter.reset(seed=0)
        assert res.observation.rgb.dtype == np.uint8
        step = adapter.step(2)
        assert step.observation.step_id == 1
    finally:
        adapter.close()


def test_minigrid_random_rollout_end_to_end_persistence(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_name="test_m1_minigrid",
        milestone="M1",
        seed=42,
        env=EnvConfig(
            backend="minigrid",
            env_id="MiniGrid-DoorKey-5x5-v0",
            max_steps=12,
            include_goal=False,
            collect_diagnostics=False,
            action_repeat=1,
        ),
        rollout=RolloutConfig(
            num_episodes=2,
            output_dir=str(tmp_path / "m1_run"),
        ),
    )
    result = run_rollout_from_config(cfg)
    out_dir = Path(result["output_dir"])
    assert (out_dir / "run_metadata.json").exists()
    assert (out_dir / "episodes_summary.json").exists()

    loaded = EpisodeReplayStore.load(out_dir / "replay")
    assert len(loaded) == result["num_transitions"]
    assert len(loaded) > 0
    ep0 = loaded.get_episode(0)
    ep1 = loaded.get_episode(1)
    assert len(ep0) > 0 and len(ep1) > 0
    assert ep0[-1].terminated or ep0[-1].truncated
    assert ep1[-1].terminated or ep1[-1].truncated
