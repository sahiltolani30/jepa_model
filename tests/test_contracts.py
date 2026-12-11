"""Unit tests for core ACWL data contracts, action mapping, and config loading."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from acwl.agents import RandomAgent
from acwl.config import EnvConfig, ExperimentConfig, RolloutConfig, load_config
from acwl.contracts.types import (
    ActionSpaceSpec,
    AgentObservation,
    EnvStep,
    EpisodeSummary,
    TransitionRecord,
)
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


def test_strict_int_validation_rejects_booleans_across_contracts() -> None:
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(TypeError, match="bool"):
        AgentObservation(rgb=rgb, env_id="test-v0", episode_id=True, step_id=0)
    with pytest.raises(TypeError, match="bool"):
        AgentObservation(rgb=rgb, env_id="test-v0", episode_id=0, step_id=False)

    obs = AgentObservation(rgb=rgb, env_id="test-v0", episode_id=0, step_id=0)
    with pytest.raises(TypeError, match="bool"):
        EnvStep(observation=obs, reward=0.0, terminated=False, truncated=False, action_repeat=True)
    with pytest.raises(ValueError, match="action_repeat"):
        EnvStep(observation=obs, reward=0.0, terminated=False, truncated=False, action_repeat=0)

    with pytest.raises(TypeError, match="bool"):
        ActionSpaceSpec(space_type="Discrete", n=True)
    with pytest.raises(TypeError, match="bool"):
        ActionSpaceSpec(space_type="Discrete", n=3, start=False)


def test_transition_record_strict_validation_and_action_native_variants() -> None:
    schema = load_transition_schema()
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    other_shape = np.zeros((10, 8, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="shape"):
        TransitionRecord(
            schema_version=SCHEMA_VERSION,
            preprocessing_version=PREPROCESSING_VERSION,
            env_id="test-v0",
            episode_id=0,
            step_id=0,
            seed=0,
            obs_rgb=frame,
            next_obs_rgb=other_shape,
            obs_frame_id="f0",
            next_obs_frame_id="f1",
            action_native=0,
            action_token=0,
            action_repeat=1,
            reward=0.0,
            terminated=False,
            truncated=False,
        )

    for bad_kwargs in [
        {"env_id": ""},
        {"episode_id": -1},
        {"episode_id": True},
        {"step_id": -1},
        {"step_id": False},
        {"seed": True},
        {"action_repeat": True},
        {"action_repeat": 0},
        {"action_native": True},
        {"action_native": np.bool_(True)},
        {"action_native": 1.5},
        {"action_native": np.float32(1.0)},
        {"action_native": np.array(1.5)},
        {"action_native": np.array([1.5, 2.0], dtype=np.float32)},
        {"action_native": [1.5, 2.0]},
        {"action_native": [True, False]},
        {"action_native": np.array([True, False], dtype=np.bool_)},
        {"action_native": [float("nan")]},
        {"action_native": [float("inf")]},
        {"action_native": (True, False)},
        {"action_native": (1.5, 2.0)},
        {"action_native": (float("nan"),)},
        {"action_native": ()},
        {"action_native": np.array([np.nan], dtype=np.float64)},
        {"action_native": np.array([-np.inf], dtype=np.float64)},
        {"action_native": []},
        {"action_native": np.array([], dtype=np.int64)},
        {"action_native": np.array([[1, 2]], dtype=np.int64)},
        {"action_native": np.array(1.5, dtype=np.float64)},
        {"action_native": np.array(True, dtype=np.bool_)},
        {"terminated": 1},
        {"truncated": 0},
        {"run_id": ""},
    ]:
        kwargs: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "env_id": "test-v0",
            "episode_id": 0,
            "step_id": 0,
            "seed": 42,
            "obs_rgb": frame,
            "next_obs_rgb": frame,
            "obs_frame_id": "f0",
            "next_obs_frame_id": "f0",
            "action_native": 1,
            "action_token": 1,
            "action_repeat": 1,
            "reward": 0.0,
            "terminated": False,
            "truncated": False,
        }
        kwargs.update(bad_kwargs)
        with pytest.raises((TypeError, ValueError)):
            TransitionRecord(**kwargs)  # type: ignore[arg-type]

    for native in (
        1,
        np.int64(2),
        np.array(3, dtype=np.int32),
        [1, 2],
        (4, np.int64(5)),
        np.array([0, 1], dtype=np.int64),
    ):
        rec = TransitionRecord(
            schema_version=SCHEMA_VERSION,
            preprocessing_version=PREPROCESSING_VERSION,
            env_id="test-v0",
            episode_id=0,
            step_id=0,
            seed=42,
            obs_rgb=frame,
            next_obs_rgb=frame,
            obs_frame_id="f0",
            next_obs_frame_id="f0",
            action_native=native,
            action_token=1,
            action_repeat=1,
            reward=0.0,
            terminated=False,
            truncated=False,
            run_id="run_abc",
        )
        meta = rec.metadata_dict()
        assert meta["run_id"] == "run_abc"
        validate_transition_metadata(meta, schema=schema)

    # JSON schema must independently reject boolean/float arrays in action_native
    bad_meta = rec.metadata_dict()
    for bad_native in ([True, False], [1.5], [], True, 1.5):
        candidate = dict(bad_meta)
        candidate["action_native"] = bad_native
        with pytest.raises(Exception):
            validate_transition_metadata(candidate, schema=schema)


def test_transition_record_action_native_is_immutable_against_caller_mutation() -> None:
    schema = load_transition_schema()
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    def _make_rec(native: object) -> TransitionRecord:
        return TransitionRecord(
            schema_version=SCHEMA_VERSION,
            preprocessing_version=PREPROCESSING_VERSION,
            env_id="test-v0",
            episode_id=0,
            step_id=0,
            seed=42,
            obs_rgb=frame,
            next_obs_rgb=frame,
            obs_frame_id="f0",
            next_obs_frame_id="f0",
            action_native=native,  # type: ignore[arg-type]
            action_token=1,
            action_repeat=1,
            reward=0.0,
            terminated=False,
            truncated=False,
        )

    caller_list: list[object] = [1, 2]
    rec_list = _make_rec(caller_list)
    assert isinstance(rec_list.action_native, tuple)
    assert rec_list.action_native == (1, 2)
    caller_list[0] = True
    caller_list.append(99)
    assert rec_list.action_native == (1, 2)
    meta_list = rec_list.metadata_dict()
    assert meta_list["action_native"] == [1, 2]
    validate_transition_metadata(meta_list, schema=schema)

    caller_arr = np.array([3, 4], dtype=np.int64)
    rec_arr = _make_rec(caller_arr)
    assert isinstance(rec_arr.action_native, tuple)
    assert rec_arr.action_native == (3, 4)
    caller_arr[0] = 999
    assert rec_arr.action_native == (3, 4)
    meta_arr = rec_arr.metadata_dict()
    assert meta_arr["action_native"] == [3, 4]
    validate_transition_metadata(meta_arr, schema=schema)

    scalar_arr = np.array(7, dtype=np.int32)
    rec_scalar = _make_rec(scalar_arr)
    assert type(rec_scalar.action_native) is int
    assert rec_scalar.action_native == 7
    scalar_arr[...] = 88
    assert rec_scalar.action_native == 7
    assert rec_scalar.metadata_dict()["action_native"] == 7


def test_config_strict_type_validation_rejects_coercion(tmp_path: Path) -> None:
    def _write_yaml(name: str, content: str) -> Path:
        p = tmp_path / name
        p.write_text(content, encoding="utf-8")
        return p

    base_env = (
        "env:\n"
        "  backend: toy\n"
        "  env_id: acwl/DeterministicToy-v0\n"
        "  grid_size: 5\n"
        "  max_steps: 10\n"
        "  include_goal: false\n"
        "  collect_diagnostics: false\n"
        "  action_repeat: 1\n"
        "rollout:\n"
        "  num_episodes: 2\n"
        "  output_dir: runs/test\n"
    )

    null_name = _write_yaml(
        "null_name.yaml",
        "experiment_name: null\nmilestone: M0\nseed: 42\n" + base_env,
    )
    with pytest.raises(TypeError, match="experiment_name"):
        load_config(null_name)

    bool_seed = _write_yaml(
        "bool_seed.yaml",
        "experiment_name: exp\nmilestone: M0\nseed: true\n" + base_env,
    )
    with pytest.raises(TypeError, match="seed"):
        load_config(bool_seed)

    bool_grid = _write_yaml(
        "bool_grid.yaml",
        (
            "experiment_name: exp\nmilestone: M0\nseed: 1\n"
            "env:\n  backend: toy\n  env_id: test\n  grid_size: true\n"
            "rollout:\n  num_episodes: 1\n  output_dir: runs/x\n"
        ),
    )
    with pytest.raises(TypeError, match="grid_size"):
        load_config(bool_grid)

    str_bool_flag = _write_yaml(
        "str_flag.yaml",
        (
            "experiment_name: exp\nmilestone: M0\nseed: 1\n"
            "env:\n  backend: toy\n  env_id: test\n  include_goal: 'false'\n"
            "rollout:\n  num_episodes: 1\n  output_dir: runs/x\n"
        ),
    )
    with pytest.raises(TypeError, match="include_goal"):
        load_config(str_bool_flag)

    with pytest.raises(TypeError, match="action_repeat"):
        EnvConfig(backend="toy", env_id="test", action_repeat=True)
    with pytest.raises(TypeError, match="num_episodes"):
        RolloutConfig(num_episodes=True)
    with pytest.raises(TypeError, match="seed"):
        ExperimentConfig(
            experiment_name="exp",
            milestone="M0",
            seed=False,
            env=EnvConfig(backend="toy", env_id="test"),
            rollout=RolloutConfig(),
        )


def test_finite_number_rejects_complex_and_bool_scalars() -> None:
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    obs = AgentObservation(rgb=rgb, env_id="test-v0", episode_id=0, step_id=0)
    for bad_scalar in (complex(1, 2), np.complex64(1 + 2j), np.complex128(3 - 1j), True, np.bool_(True)):
        with pytest.raises(TypeError):
            EnvStep(observation=obs, reward=bad_scalar, terminated=False, truncated=False)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            EpisodeSummary(
                env_id="test-v0",
                episode_id=0,
                seed=0,
                num_steps=1,
                total_reward=bad_scalar,  # type: ignore[arg-type]
                terminated=False,
                truncated=False,
            )
        with pytest.raises(TypeError):
            TransitionRecord(
                schema_version=SCHEMA_VERSION,
                preprocessing_version=PREPROCESSING_VERSION,
                env_id="test-v0",
                episode_id=0,
                step_id=0,
                seed=0,
                obs_rgb=rgb,
                next_obs_rgb=rgb,
                obs_frame_id="f0",
                next_obs_frame_id="f0",
                action_native=0,
                action_token=0,
                action_repeat=1,
                reward=bad_scalar,  # type: ignore[arg-type]
                terminated=False,
                truncated=False,
            )


def test_action_space_spec_coerces_sequence_action_names_and_rejects_invalid() -> None:
    caller_names = ["left", "right"]
    spec = ActionSpaceSpec(space_type="Discrete", n=2, action_names=caller_names)  # type: ignore[arg-type]
    assert isinstance(spec.action_names, tuple)
    assert spec.action_names == ("left", "right")
    caller_names[0] = "mutated"
    assert spec.action_names == ("left", "right")

    space = gym.spaces.Discrete(2)
    from_gym = ActionSpaceSpec.from_gym_space(space, action_names=["up", "down"])
    assert isinstance(from_gym.action_names, tuple)
    assert from_gym.action_names == ("up", "down")

    for bad_names in ("ab", b"ab", [1, 2], ("a", 2), {"a", "b"}, 123):
        with pytest.raises(TypeError):
            ActionSpaceSpec(space_type="Discrete", n=2, action_names=bad_names)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ActionSpaceSpec.from_gym_space(space, action_names=bad_names)  # type: ignore[arg-type]


def test_random_agent_validates_seed_and_include_goal() -> None:
    spec = ActionSpaceSpec(space_type="Discrete", n=3)
    agent = RandomAgent(spec, seed=np.int64(7), include_goal=True)  # type: ignore[arg-type]
    assert agent.action_space_spec == spec

    for bad_seed in (True, False, np.bool_(True), 1.5, "0"):
        with pytest.raises(TypeError):
            RandomAgent(spec, seed=bad_seed)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        RandomAgent(spec, seed=-1)

    for bad_include_goal in ("false", "true", 1, 0, None):
        with pytest.raises(TypeError, match="include_goal"):
            RandomAgent(spec, seed=0, include_goal=bad_include_goal)  # type: ignore[arg-type]
