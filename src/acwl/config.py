"""YAML/JSON configuration loading and validation for ACWL experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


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
        if self.backend not in {"toy", "minigrid"}:
            raise ValueError(f"Unsupported env backend for M0/M1: {self.backend}")
        if not self.env_id:
            raise ValueError("env.env_id must be non-empty")
        if self.grid_size < 3:
            raise ValueError(f"env.grid_size must be >= 3, got {self.grid_size}")
        if self.max_steps < 1:
            raise ValueError(f"env.max_steps must be >= 1, got {self.max_steps}")
        if self.action_repeat < 1:
            raise ValueError(f"env.action_repeat must be >= 1, got {self.action_repeat}")


@dataclass(frozen=True)
class RolloutConfig:
    """Rollout collection and storage configuration."""

    num_episodes: int = 5
    output_dir: str = "runs/default"

    def __post_init__(self) -> None:
        if self.num_episodes < 1:
            raise ValueError(
                f"rollout.num_episodes must be >= 1, got {self.num_episodes}"
            )
        if not self.output_dir:
            raise ValueError("rollout.output_dir must be non-empty")


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment configuration."""

    experiment_name: str
    milestone: str
    seed: int
    env: EnvConfig
    rollout: RolloutConfig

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

    env_raw = raw.get("env")
    rollout_raw = raw.get("rollout")
    if not isinstance(env_raw, dict):
        raise ValueError("Config missing required 'env' mapping")
    if not isinstance(rollout_raw, dict):
        raise ValueError("Config missing required 'rollout' mapping")

    return ExperimentConfig(
        experiment_name=str(raw["experiment_name"]),
        milestone=str(raw["milestone"]),
        seed=int(raw["seed"]),
        env=EnvConfig(**env_raw),
        rollout=RolloutConfig(**rollout_raw),
    )
