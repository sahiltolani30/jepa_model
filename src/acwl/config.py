"""YAML/JSON configuration loading and validation for ACWL experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


def _require_exact_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    """Validate that value is an int (never a bool) and optionally >= min_value."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_exact_str(value: Any, name: str) -> str:
    """Validate that value is a non-empty string."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError(f"{name} must be non-empty")
    return value


def _require_exact_bool(value: Any, name: str) -> bool:
    """Validate that value is a boolean."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class EnvConfig:
    """Environment configuration for M0/M1 adapters."""

    backend: str
    env_id: str
    grid_size: int = 5
    max_steps: int = 100
    include_goal: bool = False
    collect_diagnostics: bool = False
    action_repeat: int = 1

    def __post_init__(self) -> None:
        _require_exact_str(self.backend, "env.backend")
        if self.backend not in {"toy", "minigrid"}:
            raise ValueError(f"Unsupported env backend for M0/M1: {self.backend}")
        _require_exact_str(self.env_id, "env.env_id")
        _require_exact_int(self.grid_size, "env.grid_size", min_value=3)
        _require_exact_int(self.max_steps, "env.max_steps", min_value=1)
        _require_exact_bool(self.include_goal, "env.include_goal")
        _require_exact_bool(self.collect_diagnostics, "env.collect_diagnostics")
        _require_exact_int(self.action_repeat, "env.action_repeat", min_value=1)


@dataclass(frozen=True)
class RolloutConfig:
    """Rollout collection and storage configuration."""

    num_episodes: int = 5
    output_dir: str = "runs/default"

    def __post_init__(self) -> None:
        _require_exact_int(self.num_episodes, "rollout.num_episodes", min_value=1)
        _require_exact_str(self.output_dir, "rollout.output_dir")


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment configuration."""

    experiment_name: str
    milestone: str
    seed: int
    env: EnvConfig
    rollout: RolloutConfig

    def __post_init__(self) -> None:
        _require_exact_str(self.experiment_name, "experiment_name")
        _require_exact_str(self.milestone, "milestone")
        _require_exact_int(self.seed, "seed")
        if not isinstance(self.env, EnvConfig):
            raise TypeError(f"env must be an EnvConfig, got {type(self.env).__name__}")
        if not isinstance(self.rollout, RolloutConfig):
            raise TypeError(
                f"rollout must be a RolloutConfig, got {type(self.rollout).__name__}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Convert config to plain dictionary for reproducible serialization."""
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Config at {cfg_path} must deserialize to a mapping")

    for required_key in ("experiment_name", "milestone", "seed"):
        if required_key not in raw:
            raise ValueError(f"Config missing required '{required_key}' field")

    env_raw = raw.get("env")
    rollout_raw = raw.get("rollout")
    if not isinstance(env_raw, dict):
        raise ValueError("Config missing required 'env' mapping")
    if not isinstance(rollout_raw, dict):
        raise ValueError("Config missing required 'rollout' mapping")

    return ExperimentConfig(
        experiment_name=raw["experiment_name"],
        milestone=raw["milestone"],
        seed=raw["seed"],
        env=EnvConfig(**env_raw),
        rollout=RolloutConfig(**rollout_raw),
    )
