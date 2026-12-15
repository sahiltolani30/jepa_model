"""Contract tests for M3 configuration dataclasses and YAML loader."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from acwl.config import (
    EnvConfig,
    M2ModelConfig,
    M3ExperimentConfig,
    M3MemoryConfig,
    load_m3_config,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_load_m3_config_phase_a_round_trip(tmp_path: Path) -> None:
    """Loading configs/m3_minigrid_phase_a.yaml and re-serializing round-trips cleanly."""
    cfg_path = _repo_root() / "configs" / "m3_minigrid_phase_a.yaml"
    cfg = load_m3_config(cfg_path)

    assert isinstance(cfg, M3ExperimentConfig)
    assert isinstance(cfg.memory, M3MemoryConfig)
    assert cfg.experiment_name == "m3_minigrid_phase_a"
    assert cfg.milestone == "M3"
    assert cfg.seed == cfg.training.seed == 42
    assert cfg.eval_seeds == (42, 43, 44)
    assert cfg.memory.key_grid_size == 2
    assert cfg.memory.value_grid_size == 2
    assert cfg.memory.retrieval_scope == "k0_only"
    assert cfg.memory.freeze_base_model is True
    assert cfg.memory.allow_online_records is False
    assert cfg.memory.allow_online_retrieval is False
    assert cfg.memory.allow_online_hit_updates is False

    # Round-trip via to_dict() -> YAML -> load_m3_config
    payload = cfg.to_dict()
    round_trip_path = tmp_path / "round_trip_m3.yaml"
    round_trip_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    reloaded = load_m3_config(round_trip_path)
    assert reloaded == cfg


def test_m3_memory_config_safety_defaults() -> None:
    """M3MemoryConfig enforces R6 online-disabled, k0_only, and Mode-1 defaults."""
    mem = M3MemoryConfig()
    assert mem.allow_online_records is False
    assert mem.allow_online_retrieval is False
    assert mem.allow_online_hit_updates is False
    assert mem.retrieval_scope == "k0_only"
    assert mem.freeze_base_model is True
    assert mem.key_grid_size in {2, 4}


@pytest.mark.parametrize("bad_key_grid_size", [1, 3, 8])
def test_m3_memory_config_rejects_invalid_key_grid_size(bad_key_grid_size: int) -> None:
    """key_grid_size outside {2, 4} is rejected in M3 Phase A."""
    with pytest.raises(ValueError, match="key_grid_size"):
        M3MemoryConfig(key_grid_size=bad_key_grid_size)


@pytest.mark.parametrize("bad_scope", ["all", "k_all", "k0_and_k1", ""])
def test_m3_memory_config_rejects_non_k0_only_retrieval_scope(bad_scope: str) -> None:
    """retrieval_scope other than 'k0_only' is rejected."""
    with pytest.raises(ValueError, match="retrieval_scope"):
        M3MemoryConfig(retrieval_scope=bad_scope)


def test_m3_memory_config_rejects_unfrozen_base_model() -> None:
    """freeze_base_model=False is rejected in M3 Phase A (Mode 1 enforced)."""
    with pytest.raises(ValueError, match="freeze_base_model"):
        M3MemoryConfig(freeze_base_model=False)


def test_m3_experiment_config_rejects_indivisible_latent_dim_and_num_heads() -> None:
    """model.latent_dim % memory.num_heads != 0 raises ValueError."""
    with pytest.raises(ValueError, match="divisible"):
        M3ExperimentConfig(
            experiment_name="bad_heads",
            milestone="M3",
            env=EnvConfig(backend="minigrid", env_id="MiniGrid-DoorKey-5x5-v0"),
            model=M2ModelConfig(latent_dim=128),
            memory=M3MemoryConfig(num_heads=3),
        )


def test_m3_config_additional_validation_guards(tmp_path: Path) -> None:
    """Validation guards catch bad calibration candidates, eviction weights, eval_seeds, and YAML keys."""
    with pytest.raises(ValueError, match="calibration_key_grid_candidates"):
        M3MemoryConfig(calibration_key_grid_candidates=())
    with pytest.raises(ValueError, match="calibration_key_grid_candidates"):
        M3MemoryConfig(calibration_key_grid_candidates=(2, 2))
    with pytest.raises(ValueError, match="calibration_key_grid_candidates"):
        M3MemoryConfig(calibration_key_grid_candidates=(2, 3))

    with pytest.raises(ValueError, match="eviction_weights"):
        M3MemoryConfig(eviction_weights=(1.0, 0.5, 0.2))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="eval_seeds"):
        M3ExperimentConfig(
            experiment_name="bad_seeds",
            milestone="M3",
            env=EnvConfig(backend="minigrid", env_id="MiniGrid-DoorKey-5x5-v0"),
            eval_seeds=(),
        )

    bad_yaml = tmp_path / "bad_unknown_key.yaml"
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "experiment_name": "x",
                "milestone": "M3",
                "env": {"backend": "minigrid", "env_id": "MiniGrid-DoorKey-5x5-v0"},
                "unexpected_key": 123,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown top-level config keys"):
        load_m3_config(bad_yaml)
