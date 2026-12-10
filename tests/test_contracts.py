"""Unit tests for core ACWL data contracts, action mapping, and config loading."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from acwl.config import load_config
from acwl.contracts.types import ActionSpaceSpec, AgentObservation, TransitionRecord
from acwl.contracts.validation import (
    PREPROCESSING_VERSION,
    SCHEMA_VERSION,
    load_transition_schema,
    validate_action_token,
    validate_transition_metadata,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_agent_observation_validates_rgb_uint8_hwc() -> None:
    rgb = np.zeros((16, 20, 3), dtype=np.uint8)
    obs = AgentObservation(rgb=rgb, env_id="test-v0", episode_id=0, step_id=0)
    assert obs.rgb.shape == (16, 20, 3)
    assert obs.rgb.dtype == np.uint8
    assert obs.channel_order == "RGB"
    assert obs.rgb.flags.writeable is False

    # Mutating original input array must not mutate AgentObservation.rgb
    rgb[0, 0, 0] = 255
    assert int(obs.rgb[0, 0, 0]) == 0


@pytest.mark.parametrize(
    "bad_array,exc",
    [
        (np.zeros((16, 20, 3), dtype=np.float32), TypeError),
        (np.zeros((16, 20), dtype=np.uint8), ValueError),
        (np.zeros((16, 20, 4), dtype=np.uint8), ValueError),
        (np.zeros((0, 20, 3), dtype=np.uint8), ValueError),
    ],
)
def test_agent_observation_rejects_invalid_rgb(bad_array: np.ndarray, exc: type[Exception]) -> None:
    with pytest.raises(exc):
        AgentObservation(rgb=bad_array, env_id="test-v0", episode_id=0, step_id=0)


def test_agent_observation_rejects_proprioception_and_excludes_metadata_in_model_input() -> None:
    rgb = np.ones((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="proprioception"):
        AgentObservation(
            rgb=rgb,
            env_id="test-v0",
            episode_id=0,
            step_id=0,
            proprioception=np.zeros((2,), dtype=np.float32),
        )

    obs = AgentObservation(
        rgb=rgb,
        env_id="test-v0",
        episode_id=3,
        step_id=9,
        goal="open door",
    )
    pixel_only = obs.to_model_input(include_goal=False)
    assert set(pixel_only.keys()) == {"rgb"}
    with_goal = obs.to_model_input(include_goal=True)
    assert set(with_goal.keys()) == {"rgb", "goal"}
    assert with_goal["goal"] == "open door"


def test_action_space_spec_handles_offset_discrete_and_rejects_invalid_tokens() -> None:
    space = gym.spaces.Discrete(5, start=2)
    spec = ActionSpaceSpec.from_gym_space(space, action_names=("a", "b", "c", "d", "e"))
    assert spec.n == 5
    assert spec.start == 2
    assert spec.to_native(0) == 2
    assert spec.to_native(4) == 6
    assert spec.to_token(2) == 0
    assert spec.to_token(6) == 4
    assert spec.action_name(1) == "b"
    assert validate_action_token(3, spec) == 3

    for bad_token in (-1, 5, True, 1.5):
        with pytest.raises((ValueError, TypeError)):
            spec.to_native(bad_token)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        ActionSpaceSpec.from_gym_space(gym.spaces.Box(low=-1.0, high=1.0, shape=(2,)))


def test_transition_metadata_validates_against_json_schema() -> None:
    schema = load_transition_schema()
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    rec = TransitionRecord(
        schema_version=SCHEMA_VERSION,
        preprocessing_version=PREPROCESSING_VERSION,
        env_id="test-v0",
        episode_id=0,
        step_id=0,
        seed=42,
        obs_rgb=frame,
        next_obs_rgb=frame,
        obs_frame_id="sha256_0001",
        next_obs_frame_id="sha256_0001",
        action_native=1,
        action_token=1,
        action_repeat=1,
        reward=0.0,
        terminated=False,
        truncated=False,
        goal=None,
    )
    validate_transition_metadata(rec.metadata_dict(), schema=schema)


def test_yaml_configs_load_cleanly() -> None:
    m0 = load_config(REPO_ROOT / "configs" / "m0_toy_random.yaml")
    m1 = load_config(REPO_ROOT / "configs" / "m1_minigrid_random.yaml")
    assert m0.milestone == "M0"
    assert m0.env.backend == "toy"
    assert m1.milestone == "M1"
    assert m1.env.backend == "minigrid"
