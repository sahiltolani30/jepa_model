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
from acwl.envs import CapturePreResetWrapper, MiniGridPixelAdapter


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
    adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-DoorKey-5x5-v0-reduced",
        include_goal=False,
        collect_diagnostics=False,
        action_repeat=1,
        env=wrapped,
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


def test_minigrid_terminal_goal_reached_returns_terminated_and_positive_reward() -> None:
    adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-Empty-5x5-v0",
        max_steps=20,
        include_goal=False,
        collect_diagnostics=True,
    )
    try:
        adapter.reset(seed=0, episode_id=0)
        # MiniGrid-Empty-5x5-v0 starts at (1, 1) facing right; goal is at (3, 3).
        # forward (2), forward (2), right (1), forward (2), forward (2) reaches (3, 3).
        actions = [2, 2, 1, 2, 2]
        last_step = None
        for idx, act in enumerate(actions):
            last_step = adapter.step(act)
            if idx < len(actions) - 1:
                assert last_step.terminated is False
                assert last_step.truncated is False

        assert last_step is not None
        assert last_step.terminated is True
        assert last_step.truncated is False
        assert last_step.episode_ended is True
        assert last_step.reward > 0.0
        assert last_step.diagnostics is not None
        assert last_step.diagnostics.state_vector is not None
        assert tuple(int(v) for v in last_step.diagnostics.state_vector[:2]) == (3, 3)
    finally:
        adapter.close()


class _SameStepAutoresetWrapper(gym.Wrapper[Any, Any, Any, Any]):
    """Simulates a legacy/vector same-step autoreset wrapper calling reset() on done."""

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        info_dict = dict(info) if info is not None else {}
        if terminated or truncated:
            final_obs = obs
            final_info = dict(info_dict)
            reset_obs, reset_info = self.env.reset()
            out_info = dict(reset_info) if reset_info is not None else {}
            out_info["final_observation"] = final_obs
            out_info["final_info"] = final_info
            return reset_obs, float(reward), bool(terminated), bool(truncated), out_info
        return obs, float(reward), bool(terminated), bool(truncated), info_dict


def test_minigrid_same_step_autoreset_with_capture_wrapper_preserves_final_frame() -> None:
    ref_adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-Empty-5x5-v0",
        max_steps=20,
        collect_diagnostics=True,
    )
    wrapped_env = _SameStepAutoresetWrapper(
        CapturePreResetWrapper(
            gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array", max_steps=20)
        )
    )
    auto_adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-Empty-5x5-v0",
        collect_diagnostics=True,
        env=wrapped_env,
    )
    try:
        r_ref = ref_adapter.reset(seed=0, episode_id=0)
        r_auto = auto_adapter.reset(seed=0, episode_id=0)
        assert np.array_equal(r_ref.observation.rgb, r_auto.observation.rgb)

        for act in [2, 2, 1, 2]:
            s_ref = ref_adapter.step(act)
            s_auto = auto_adapter.step(act)
            assert np.array_equal(s_ref.observation.rgb, s_auto.observation.rgb)

        final_ref = ref_adapter.step(2)
        final_auto = auto_adapter.step(2)
        assert final_ref.terminated is True and final_auto.terminated is True
        assert final_auto.reward == pytest.approx(final_ref.reward)
        # Must match the pre-reset terminal goal frame, NOT the post-reset initial frame
        assert np.array_equal(final_auto.observation.rgb, final_ref.observation.rgb)
        assert not np.array_equal(final_auto.observation.rgb, r_auto.observation.rgb)
        assert final_auto.diagnostics is not None
        assert final_ref.diagnostics is not None
        assert np.allclose(
            final_auto.diagnostics.state_vector,
            final_ref.diagnostics.state_vector,
        )
        assert final_auto.diagnostics.object_annotations == final_ref.diagnostics.object_annotations
    finally:
        ref_adapter.close()
        auto_adapter.close()


def test_minigrid_same_step_autoreset_without_capture_wrapper_fails_loudly() -> None:
    wrapped_env = _SameStepAutoresetWrapper(
        gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array", max_steps=2)
    )
    adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-Empty-5x5-v0",
        collect_diagnostics=False,
        env=wrapped_env,
    )
    try:
        adapter.reset(seed=0, episode_id=0)
        step1 = adapter.step(1)
        assert not step1.episode_ended
        with pytest.raises(RuntimeError, match="Same-step autoreset detected"):
            adapter.step(1)
    finally:
        adapter.close()


def test_capture_pre_reset_wrapper_detects_incorrect_ordering_and_preserves_final_rgb() -> None:
    # Incorrect ordering: CapturePreResetWrapper placed OUTSIDE SameStepAutoresetWrapper
    misordered = CapturePreResetWrapper(
        _SameStepAutoresetWrapper(
            gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array", max_steps=2)
        )
    )
    misordered.reset(seed=0)
    _, _, term1, trunc1, _ = misordered.step(1)
    assert not (term1 or trunc1)
    with pytest.raises(RuntimeError, match="incorrect wrapper ordering|underneath"):
        misordered.step(1)
    misordered.close()

    # Preserves existing valid final_rgb if an outer CapturePreResetWrapper wraps an inner one
    base = gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array", max_steps=2)
    ref = gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array", max_steps=2)
    base.reset(seed=0)
    ref.reset(seed=0)
    double_wrapped = CapturePreResetWrapper(CapturePreResetWrapper(base))
    double_wrapped.step(1)
    ref.step(1)
    _, _, _, _, info = double_wrapped.step(1)
    ref.step(1)
    expected_final = ref.render()
    assert np.array_equal(info["final_rgb"], expected_final)
    double_wrapped.close()
    ref.close()


def test_minigrid_deterministic_seeded_runs() -> None:
    actions = [1, 2, 0, 2, 1, 2]
    a1 = MiniGridPixelAdapter(env_id="MiniGrid-DoorKey-5x5-v0", max_steps=12)
    a2 = MiniGridPixelAdapter(env_id="MiniGrid-DoorKey-5x5-v0", max_steps=12)
    try:
        r1 = a1.reset(seed=77, episode_id=0)
        r2 = a2.reset(seed=77, episode_id=0)
        assert r1.observation.rgb.tobytes() == r2.observation.rgb.tobytes()
        for act in actions:
            s1 = a1.step(act)
            s2 = a2.step(act)
            assert s1.observation.rgb.tobytes() == s2.observation.rgb.tobytes()
            assert s1.reward == s2.reward
            assert s1.terminated == s2.terminated
            assert s1.truncated == s2.truncated
            assert s1.action_repeat == s2.action_repeat
    finally:
        a1.close()
        a2.close()


def test_minigrid_action_repeat_early_end_records_actual_substeps() -> None:
    adapter = MiniGridPixelAdapter(
        env_id="MiniGrid-Empty-5x5-v0",
        max_steps=4,
        action_repeat=3,
    )
    try:
        adapter.reset(seed=0, episode_id=0)
        s1 = adapter.step(1)  # executes 3 sub-steps (step 1..3)
        assert s1.action_repeat == 3
        assert not s1.episode_ended

        s2 = adapter.step(1)  # truncates on 1st sub-step (step 4 == max_steps)
        assert s2.truncated is True
        assert s2.terminated is False
        assert s2.action_repeat == 1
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
