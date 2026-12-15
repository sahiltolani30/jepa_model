"""YAML/JSON configuration loading and validation for ACWL experiments."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any

import yaml


def _require_exact_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate that value is an int (never a bool) and optionally within [min_value, max_value]."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    exclusive_min: float | None = None,
    exclusive_max: float | None = None,
) -> float:
    """Validate that value is a finite real number (never bool/complex) within bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fval}")
    if exclusive_min is not None and fval <= exclusive_min:
        raise ValueError(f"{name} must be > {exclusive_min}, got {fval}")
    if exclusive_max is not None and fval >= exclusive_max:
        raise ValueError(f"{name} must be < {exclusive_max}, got {fval}")
    return fval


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


@dataclass(frozen=True)
class M2ModelConfig:
    """World-model architecture hyperparameters for M2/M3.

    Note:
        Numeric defaults below are PROVISIONAL per ``docs/04_MODEL_SELECTION.md``
        and must be confirmed on pilot validation runs before freezing.
    """

    channels: tuple[int, ...] = (32, 64, 128, 128)  # PROVISIONAL
    latent_dim: int = 128  # PROVISIONAL
    predictor_hidden_dim: int = 128  # PROVISIONAL
    action_embed_dim: int = 64  # PROVISIONAL
    context_length: int = 4  # PROVISIONAL
    include_goal: bool = False
    action_agnostic: bool = False
    normalize_features: bool = True  # PROVISIONAL
    target_grid_size: int | None = None  # PROVISIONAL

    def __post_init__(self) -> None:
        if isinstance(self.channels, (str, bytes, dict)) or not isinstance(
            self.channels, Sequence
        ):
            raise TypeError(
                f"model.channels must be a sequence of 4 positive ints, got {type(self.channels).__name__}"
            )
        if len(self.channels) != 4:
            raise ValueError(
                f"model.channels must contain exactly 4 block widths, got {len(self.channels)}"
            )
        validated_channels = tuple(
            _require_exact_int(ch, f"model.channels[{idx}]", min_value=1)
            for idx, ch in enumerate(self.channels)
        )
        object.__setattr__(self, "channels", validated_channels)

        _require_exact_int(self.latent_dim, "model.latent_dim", min_value=1)
        _require_exact_int(
            self.predictor_hidden_dim, "model.predictor_hidden_dim", min_value=1
        )
        _require_exact_int(
            self.action_embed_dim, "model.action_embed_dim", min_value=1
        )
        _require_exact_int(self.context_length, "model.context_length", min_value=1)
        _require_exact_bool(self.include_goal, "model.include_goal")
        _require_exact_bool(self.action_agnostic, "model.action_agnostic")
        _require_exact_bool(self.normalize_features, "model.normalize_features")
        if self.target_grid_size is not None:
            _require_exact_int(
                self.target_grid_size, "model.target_grid_size", min_value=1
            )


@dataclass(frozen=True)
class M2LossConfig:
    """Loss and regularization hyperparameters for M2/M3 world-model training.

    Note:
        Numeric defaults below are PROVISIONAL per ``docs/04_MODEL_SELECTION.md``
        and must be confirmed on pilot validation runs before freezing.
    """

    prediction_horizon: int = 4  # PROVISIONAL
    horizon_weights: tuple[float, ...] | None = None  # PROVISIONAL
    huber_delta: float = 1.0  # PROVISIONAL
    one_step_weight: float = 0.5  # PROVISIONAL
    lambda_var: float = 0.05  # PROVISIONAL
    lambda_cov: float = 0.01  # PROVISIONAL
    variance_gamma: float = 1.0  # PROVISIONAL

    def __post_init__(self) -> None:
        _require_exact_int(
            self.prediction_horizon, "loss.prediction_horizon", min_value=1
        )
        if self.horizon_weights is not None:
            if isinstance(self.horizon_weights, (str, bytes, dict)) or not isinstance(
                self.horizon_weights, Sequence
            ):
                raise TypeError(
                    "loss.horizon_weights must be a sequence of finite floats or None, "
                    f"got {type(self.horizon_weights).__name__}"
                )
            if len(self.horizon_weights) != self.prediction_horizon:
                raise ValueError(
                    f"loss.horizon_weights length ({len(self.horizon_weights)}) must match "
                    f"prediction_horizon ({self.prediction_horizon})"
                )
            validated_weights = tuple(
                _require_finite_float(w, f"loss.horizon_weights[{idx}]", min_value=0.0)
                for idx, w in enumerate(self.horizon_weights)
            )
            if sum(validated_weights) <= 0.0:
                raise ValueError("loss.horizon_weights must have a positive sum")
            object.__setattr__(self, "horizon_weights", validated_weights)

        _require_finite_float(self.huber_delta, "loss.huber_delta", exclusive_min=0.0)
        _require_finite_float(self.one_step_weight, "loss.one_step_weight", min_value=0.0)
        _require_finite_float(self.lambda_var, "loss.lambda_var", min_value=0.0)
        _require_finite_float(self.lambda_cov, "loss.lambda_cov", min_value=0.0)
        _require_finite_float(
            self.variance_gamma, "loss.variance_gamma", exclusive_min=0.0
        )


@dataclass(frozen=True)
class M2TrainingConfig:
    """Training, optimization, split, and artifact configuration for M2/M3.

    Note:
        Numeric defaults below are PROVISIONAL per ``docs/04_MODEL_SELECTION.md``
        and ``docs/05_TRAINING_AND_EVALUATION.md``.
    """

    batch_size: int = 32  # PROVISIONAL
    learning_rate: float = 3e-4  # PROVISIONAL
    weight_decay: float = 1e-4  # PROVISIONAL
    ema_decay: float = 0.996  # PROVISIONAL
    optimizer: str = "adamw"  # PROVISIONAL
    grad_clip_norm: float = 1.0  # PROVISIONAL
    num_steps: int = 100  # PROVISIONAL
    val_every: int = 20  # PROVISIONAL
    checkpoint_every: int = 50  # PROVISIONAL
    val_fraction: float = 0.2  # PROVISIONAL
    seed: int = 42  # PROVISIONAL
    device: str = "cpu"
    replay_dir: str = "runs/m2_minigrid/replay"
    output_dir: str = "runs/m2_minigrid"
    collect_episodes: int = 16  # PROVISIONAL
    preprocessing_version: str = "rgb_float01_v1"  # PROVISIONAL

    def __post_init__(self) -> None:
        _require_exact_int(self.batch_size, "training.batch_size", min_value=1)
        _require_finite_float(
            self.learning_rate, "training.learning_rate", exclusive_min=0.0
        )
        _require_finite_float(
            self.weight_decay, "training.weight_decay", min_value=0.0
        )
        _require_finite_float(
            self.ema_decay, "training.ema_decay", min_value=0.0, max_value=1.0
        )
        _require_exact_str(self.optimizer, "training.optimizer")
        if self.optimizer not in {"adamw", "adam"}:
            raise ValueError(
                f"training.optimizer must be 'adamw' or 'adam', got {self.optimizer!r}"
            )
        _require_finite_float(
            self.grad_clip_norm, "training.grad_clip_norm", exclusive_min=0.0
        )
        _require_exact_int(self.num_steps, "training.num_steps", min_value=1)
        _require_exact_int(self.val_every, "training.val_every", min_value=1)
        _require_exact_int(
            self.checkpoint_every, "training.checkpoint_every", min_value=1
        )
        _require_finite_float(
            self.val_fraction,
            "training.val_fraction",
            exclusive_min=0.0,
            exclusive_max=1.0,
        )
        _require_exact_int(self.seed, "training.seed", min_value=0)
        _require_exact_str(self.device, "training.device")
        _require_exact_str(self.replay_dir, "training.replay_dir")
        _require_exact_str(self.output_dir, "training.output_dir")
        _require_exact_int(
            self.collect_episodes, "training.collect_episodes", min_value=1
        )
        _require_exact_str(
            self.preprocessing_version, "training.preprocessing_version"
        )


@dataclass(frozen=True)
class M2ExperimentConfig:
    """Top-level configuration for an M2/M3 world-model training & evaluation run."""

    experiment_name: str
    milestone: str
    env: EnvConfig
    model: M2ModelConfig = field(default_factory=M2ModelConfig)
    loss: M2LossConfig = field(default_factory=M2LossConfig)
    training: M2TrainingConfig = field(default_factory=M2TrainingConfig)

    def __post_init__(self) -> None:
        _require_exact_str(self.experiment_name, "experiment_name")
        _require_exact_str(self.milestone, "milestone")
        if not isinstance(self.env, EnvConfig):
            raise TypeError(f"env must be an EnvConfig, got {type(self.env).__name__}")
        if not isinstance(self.model, M2ModelConfig):
            raise TypeError(
                f"model must be an M2ModelConfig, got {type(self.model).__name__}"
            )
        if not isinstance(self.loss, M2LossConfig):
            raise TypeError(
                f"loss must be an M2LossConfig, got {type(self.loss).__name__}"
            )
        if not isinstance(self.training, M2TrainingConfig):
            raise TypeError(
                f"training must be an M2TrainingConfig, got {type(self.training).__name__}"
            )

    @property
    def seed(self) -> int:
        """Return canonical training seed for compatibility with logging helpers."""
        return self.training.seed

    def to_dict(self) -> dict[str, Any]:
        """Convert config to plain dictionary for reproducible serialization."""
        return asdict(self)


def load_m2_config(path: str | Path) -> M2ExperimentConfig:
    """Load and validate an M2ExperimentConfig from a YAML file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Config at {cfg_path} must deserialize to a mapping")

    allowed_top_keys = {
        "experiment_name",
        "milestone",
        "seed",
        "env",
        "model",
        "loss",
        "training",
    }
    unknown = set(raw.keys()) - allowed_top_keys
    if unknown:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")

    for required_key in ("experiment_name", "milestone"):
        if required_key not in raw:
            raise ValueError(f"Config missing required '{required_key}' field")

    env_raw = raw.get("env")
    if not isinstance(env_raw, dict):
        raise ValueError("Config missing required 'env' mapping")

    model_raw = raw.get("model", {})
    if not isinstance(model_raw, dict):
        raise ValueError("Config 'model' section must be a mapping")

    loss_raw = raw.get("loss", {})
    if not isinstance(loss_raw, dict):
        raise ValueError("Config 'loss' section must be a mapping")

    training_raw = raw.get("training", {})
    if not isinstance(training_raw, dict):
        raise ValueError("Config 'training' section must be a mapping")
    training_dict = dict(training_raw)

    if "seed" in raw:
        top_seed = _require_exact_int(raw["seed"], "seed", min_value=0)
        if "seed" in training_dict:
            train_seed = _require_exact_int(
                training_dict["seed"], "training.seed", min_value=0
            )
            if top_seed != train_seed:
                raise ValueError(
                    f"Top-level seed ({top_seed}) must match training.seed ({train_seed})"
                )
        else:
            training_dict["seed"] = top_seed

    return M2ExperimentConfig(
        experiment_name=raw["experiment_name"],
        milestone=raw["milestone"],
        env=EnvConfig(**env_raw),
        model=M2ModelConfig(**model_raw),
        loss=M2LossConfig(**loss_raw),
        training=M2TrainingConfig(**training_dict),
    )


@dataclass(frozen=True)
class M3MemoryConfig:
    """Episodic memory, retrieval, surprise, bridge, and validation-calibration config for M3 Phase A."""

    # EpisodicMemoryStore
    capacity: int = 4096
    key_grid_size: int = 2
    value_grid_size: int = 2
    tau_dedup: float = 0.97
    tau_outcome_dedup: float = 0.95
    tau_insert: float = 0.0
    diversity_fraction: float = 0.25
    eviction_weights: tuple[float, float, float, float] = (1.0, 0.25, 0.5, 0.2)
    max_sources_per_record: int = 16
    allow_online_records: bool = False

    # MemoryRetriever
    top_m: int = 4
    sim_floor: float = 0.0
    temperature: float = 0.1
    w_state: float = 1.0
    w_act: float = 0.25
    w_surp: float = 0.10
    w_rec: float = 0.05
    lambda_exact: float = 0.7
    require_exact_action: bool = True
    retrieval_scope: str = "k0_only"
    allow_online_retrieval: bool = False
    allow_online_hit_updates: bool = False

    # SurpriseScorer
    surprise_huber_delta: float = 1.0
    surprise_ema_decay: float = 0.99
    surprise_clip_z: float = 10.0
    surprise_eps: float = 1e-6

    # MemoryConditionedBridge & MemoryAugmentedWorldModel
    num_heads: int = 4
    mlp_hidden_dim: int | None = None
    init_alpha_mem: float = 0.0
    freeze_base_model: bool = True

    # Validation-only calibration (M3.3 / R2)
    calibrate_on_val: bool = True
    calibration_key_grid_candidates: tuple[int, ...] = (2, 4)
    calibration_sim_floor_candidates: tuple[float, ...] = (0.0, 0.5, 0.75)
    calibration_tau_outcome_candidates: tuple[float, ...] = (0.90, 0.95, 0.99)
    calibration_train_steps: int = 25
    calibration_sim_quantile: float = 0.90
    calibration_outcome_quantile: float = 0.90

    def __post_init__(self) -> None:
        _require_exact_int(self.capacity, "memory.capacity", min_value=1)
        _require_exact_int(self.key_grid_size, "memory.key_grid_size", min_value=1)
        if self.key_grid_size not in {2, 4}:
            raise ValueError(
                f"memory.key_grid_size must be 2 or 4 in M3 Phase A, got {self.key_grid_size}"
            )
        _require_exact_int(self.value_grid_size, "memory.value_grid_size", min_value=1)
        _require_finite_float(
            self.tau_dedup, "memory.tau_dedup", min_value=-1.0, max_value=1.0
        )
        _require_finite_float(
            self.tau_outcome_dedup,
            "memory.tau_outcome_dedup",
            min_value=-1.0,
            max_value=1.0,
        )
        _require_finite_float(self.tau_insert, "memory.tau_insert")
        _require_finite_float(
            self.diversity_fraction,
            "memory.diversity_fraction",
            min_value=0.0,
            exclusive_max=1.0,
        )

        if isinstance(self.eviction_weights, (str, bytes, dict)) or not isinstance(
            self.eviction_weights, Sequence
        ):
            raise TypeError(
                "memory.eviction_weights must be a sequence of 4 non-negative floats, "
                f"got {type(self.eviction_weights).__name__}"
            )
        if len(self.eviction_weights) != 4:
            raise ValueError(
                f"memory.eviction_weights must contain exactly 4 weights, got {len(self.eviction_weights)}"
            )
        validated_eviction = tuple(
            _require_finite_float(w, f"memory.eviction_weights[{idx}]", min_value=0.0)
            for idx, w in enumerate(self.eviction_weights)
        )
        object.__setattr__(self, "eviction_weights", validated_eviction)
        _require_exact_bool(self.allow_online_records, "memory.allow_online_records")

        _require_exact_int(self.top_m, "memory.top_m", min_value=1)
        _require_finite_float(
            self.sim_floor, "memory.sim_floor", min_value=-1.0, max_value=1.0
        )
        _require_finite_float(
            self.temperature, "memory.temperature", exclusive_min=0.0
        )
        _require_finite_float(self.w_state, "memory.w_state", min_value=0.0)
        _require_finite_float(self.w_act, "memory.w_act", min_value=0.0)
        _require_finite_float(self.w_surp, "memory.w_surp", min_value=0.0)
        _require_finite_float(self.w_rec, "memory.w_rec", min_value=0.0)
        _require_finite_float(
            self.lambda_exact, "memory.lambda_exact", min_value=0.0, max_value=1.0
        )
        _require_exact_bool(self.require_exact_action, "memory.require_exact_action")
        _require_exact_str(self.retrieval_scope, "memory.retrieval_scope")
        if self.retrieval_scope != "k0_only":
            raise ValueError(
                f"memory.retrieval_scope must be 'k0_only' in M3 Phase A, got {self.retrieval_scope!r}"
            )
        _require_exact_bool(self.allow_online_retrieval, "memory.allow_online_retrieval")
        _require_exact_bool(
            self.allow_online_hit_updates, "memory.allow_online_hit_updates"
        )

        _require_finite_float(
            self.surprise_huber_delta,
            "memory.surprise_huber_delta",
            exclusive_min=0.0,
        )
        _require_finite_float(
            self.surprise_ema_decay,
            "memory.surprise_ema_decay",
            min_value=0.0,
            exclusive_max=1.0,
        )
        _require_finite_float(
            self.surprise_clip_z, "memory.surprise_clip_z", exclusive_min=0.0
        )
        _require_finite_float(
            self.surprise_eps, "memory.surprise_eps", exclusive_min=0.0
        )

        _require_exact_int(self.num_heads, "memory.num_heads", min_value=1)
        if self.mlp_hidden_dim is not None:
            _require_exact_int(
                self.mlp_hidden_dim, "memory.mlp_hidden_dim", min_value=1
            )
        _require_finite_float(self.init_alpha_mem, "memory.init_alpha_mem")
        _require_exact_bool(self.freeze_base_model, "memory.freeze_base_model")
        if not self.freeze_base_model:
            raise ValueError(
                "memory.freeze_base_model must be True in M3 Phase A (Mode 1 enforced)"
            )

        _require_exact_bool(self.calibrate_on_val, "memory.calibrate_on_val")
        if isinstance(
            self.calibration_key_grid_candidates, (str, bytes, dict)
        ) or not isinstance(self.calibration_key_grid_candidates, Sequence):
            raise TypeError(
                "memory.calibration_key_grid_candidates must be a non-empty sequence of ints in {2, 4}, "
                f"got {type(self.calibration_key_grid_candidates).__name__}"
            )
        if not self.calibration_key_grid_candidates:
            raise ValueError(
                "memory.calibration_key_grid_candidates must be non-empty"
            )
        validated_cands: list[int] = []
        for idx, cand in enumerate(self.calibration_key_grid_candidates):
            c_val = _require_exact_int(
                cand, f"memory.calibration_key_grid_candidates[{idx}]", min_value=1
            )
            if c_val not in {2, 4}:
                raise ValueError(
                    f"memory.calibration_key_grid_candidates[{idx}] must be 2 or 4, got {c_val}"
                )
            validated_cands.append(c_val)
        if len(set(validated_cands)) != len(validated_cands):
            raise ValueError(
                "memory.calibration_key_grid_candidates must not contain duplicates"
            )
        object.__setattr__(
            self, "calibration_key_grid_candidates", tuple(validated_cands)
        )
        _require_exact_int(
            self.max_sources_per_record, "memory.max_sources_per_record", min_value=1
        )
        _require_exact_int(
            self.calibration_train_steps, "memory.calibration_train_steps", min_value=1
        )
        if isinstance(
            self.calibration_sim_floor_candidates, (str, bytes, dict)
        ) or not isinstance(self.calibration_sim_floor_candidates, Sequence):
            raise TypeError("memory.calibration_sim_floor_candidates must be a sequence")
        if not self.calibration_sim_floor_candidates:
            raise ValueError("memory.calibration_sim_floor_candidates must be non-empty")
        sim_cands = tuple(
            _require_finite_float(
                v, f"memory.calibration_sim_floor_candidates[{idx}]", min_value=-1.0, max_value=1.0
            )
            for idx, v in enumerate(self.calibration_sim_floor_candidates)
        )
        object.__setattr__(self, "calibration_sim_floor_candidates", sim_cands)

        if isinstance(
            self.calibration_tau_outcome_candidates, (str, bytes, dict)
        ) or not isinstance(self.calibration_tau_outcome_candidates, Sequence):
            raise TypeError("memory.calibration_tau_outcome_candidates must be a sequence")
        if not self.calibration_tau_outcome_candidates:
            raise ValueError("memory.calibration_tau_outcome_candidates must be non-empty")
        tau_cands = tuple(
            _require_finite_float(
                v, f"memory.calibration_tau_outcome_candidates[{idx}]", min_value=-1.0, max_value=1.0
            )
            for idx, v in enumerate(self.calibration_tau_outcome_candidates)
        )
        object.__setattr__(self, "calibration_tau_outcome_candidates", tau_cands)
        _require_finite_float(
            self.calibration_sim_quantile,
            "memory.calibration_sim_quantile",
            exclusive_min=0.0,
            exclusive_max=1.0,
        )
        _require_finite_float(
            self.calibration_outcome_quantile,
            "memory.calibration_outcome_quantile",
            exclusive_min=0.0,
            exclusive_max=1.0,
        )


@dataclass(frozen=True)
class M3ExperimentConfig:
    """Top-level configuration for an M3 Phase A episodic-memory experiment run."""

    experiment_name: str
    milestone: str
    env: EnvConfig
    model: M2ModelConfig = field(default_factory=M2ModelConfig)
    loss: M2LossConfig = field(default_factory=M2LossConfig)
    training: M2TrainingConfig = field(default_factory=M2TrainingConfig)
    memory: M3MemoryConfig = field(default_factory=M3MemoryConfig)
    m2_checkpoint_path: str | None = None
    counterfactual_index_path: str | None = None
    test_fraction: float = 0.2
    eval_seeds: tuple[int, ...] = (42, 43, 44)

    def __post_init__(self) -> None:
        _require_exact_str(self.experiment_name, "experiment_name")
        _require_exact_str(self.milestone, "milestone")
        if not isinstance(self.env, EnvConfig):
            raise TypeError(f"env must be an EnvConfig, got {type(self.env).__name__}")
        if not isinstance(self.model, M2ModelConfig):
            raise TypeError(
                f"model must be an M2ModelConfig, got {type(self.model).__name__}"
            )
        if not isinstance(self.loss, M2LossConfig):
            raise TypeError(
                f"loss must be an M2LossConfig, got {type(self.loss).__name__}"
            )
        if not isinstance(self.training, M2TrainingConfig):
            raise TypeError(
                f"training must be an M2TrainingConfig, got {type(self.training).__name__}"
            )
        if not isinstance(self.memory, M3MemoryConfig):
            raise TypeError(
                f"memory must be an M3MemoryConfig, got {type(self.memory).__name__}"
            )
        if self.model.latent_dim % self.memory.num_heads != 0:
            raise ValueError(
                f"model.latent_dim ({self.model.latent_dim}) must be divisible by "
                f"memory.num_heads ({self.memory.num_heads})"
            )
        if self.m2_checkpoint_path is not None:
            _require_exact_str(self.m2_checkpoint_path, "m2_checkpoint_path")
        if self.counterfactual_index_path is not None:
            _require_exact_str(
                self.counterfactual_index_path, "counterfactual_index_path"
            )
        _require_finite_float(
            self.test_fraction,
            "test_fraction",
            exclusive_min=0.0,
            exclusive_max=1.0,
        )
        if self.training.val_fraction + self.test_fraction >= 1.0:
            raise ValueError(
                f"training.val_fraction ({self.training.val_fraction}) + test_fraction ({self.test_fraction}) must be < 1.0"
            )
        if isinstance(self.eval_seeds, (str, bytes, dict)) or not isinstance(
            self.eval_seeds, Sequence
        ):
            raise TypeError(
                "eval_seeds must be a non-empty sequence of non-negative ints, "
                f"got {type(self.eval_seeds).__name__}"
            )
        if not self.eval_seeds:
            raise ValueError("eval_seeds must be non-empty")
        validated_seeds = tuple(
            _require_exact_int(s, f"eval_seeds[{idx}]", min_value=0)
            for idx, s in enumerate(self.eval_seeds)
        )
        object.__setattr__(self, "eval_seeds", validated_seeds)

    @property
    def seed(self) -> int:
        """Return canonical training seed for compatibility with logging helpers."""
        return self.training.seed

    def to_dict(self) -> dict[str, Any]:
        """Convert config to plain dictionary for reproducible serialization."""
        return asdict(self)


def load_m3_config(path: str | Path) -> M3ExperimentConfig:
    """Load and validate an M3ExperimentConfig from a YAML file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Config at {cfg_path} must deserialize to a mapping")

    allowed_top_keys = {
        "experiment_name",
        "milestone",
        "seed",
        "env",
        "model",
        "loss",
        "training",
        "memory",
        "m2_checkpoint_path",
        "counterfactual_index_path",
        "test_fraction",
        "eval_seeds",
    }
    unknown = set(raw.keys()) - allowed_top_keys
    if unknown:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")

    for required_key in ("experiment_name", "milestone"):
        if required_key not in raw:
            raise ValueError(f"Config missing required '{required_key}' field")

    env_raw = raw.get("env")
    if not isinstance(env_raw, dict):
        raise ValueError("Config missing required 'env' mapping")

    model_raw = raw.get("model", {})
    if not isinstance(model_raw, dict):
        raise ValueError("Config 'model' section must be a mapping")

    loss_raw = raw.get("loss", {})
    if not isinstance(loss_raw, dict):
        raise ValueError("Config 'loss' section must be a mapping")

    training_raw = raw.get("training", {})
    if not isinstance(training_raw, dict):
        raise ValueError("Config 'training' section must be a mapping")
    training_dict = dict(training_raw)

    memory_raw = raw.get("memory", {})
    if not isinstance(memory_raw, dict):
        raise ValueError("Config 'memory' section must be a mapping")

    if "seed" in raw:
        top_seed = _require_exact_int(raw["seed"], "seed", min_value=0)
        if "seed" in training_dict:
            train_seed = _require_exact_int(
                training_dict["seed"], "training.seed", min_value=0
            )
            if top_seed != train_seed:
                raise ValueError(
                    f"Top-level seed ({top_seed}) must match training.seed ({train_seed})"
                )
        else:
            training_dict["seed"] = top_seed

    kwargs: dict[str, Any] = {
        "experiment_name": raw["experiment_name"],
        "milestone": raw["milestone"],
        "env": EnvConfig(**env_raw),
        "model": M2ModelConfig(**model_raw),
        "loss": M2LossConfig(**loss_raw),
        "training": M2TrainingConfig(**training_dict),
        "memory": M3MemoryConfig(**memory_raw),
    }
    if "m2_checkpoint_path" in raw:
        kwargs["m2_checkpoint_path"] = raw["m2_checkpoint_path"]
    if "counterfactual_index_path" in raw:
        kwargs["counterfactual_index_path"] = raw["counterfactual_index_path"]
    if "test_fraction" in raw:
        kwargs["test_fraction"] = raw["test_fraction"]
    if "eval_seeds" in raw:
        kwargs["eval_seeds"] = raw["eval_seeds"]

    return M3ExperimentConfig(**kwargs)
