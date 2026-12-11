"""Core typed dataclasses for ACWL environment and data boundaries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np


def _validate_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    allow_np_integer: bool = True,
) -> int:
    """Validate an integer field, explicitly rejecting booleans."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    allowed: tuple[type[Any], ...] = (int, np.integer) if allow_np_integer else (int,)
    if not isinstance(value, allowed):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    int_val = int(value)
    if min_value is not None and int_val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {int_val}")
    return int_val


def _validate_non_empty_str(value: Any, name: str) -> str:
    """Validate that a field is a non-empty string."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_finite_number(value: Any, name: str) -> float:
    """Validate a finite numeric scalar, explicitly rejecting booleans and complex numbers."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError(
            f"{name} must be a real finite number, got {type(value).__name__}"
        )
    if not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}")
    fval = float(value)
    if not np.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value}")
    return fval


def _validate_and_serialize_action_native(action_native: Any) -> int | list[int]:
    """Validate and convert action_native to a JSON-serializable int or non-empty int list.

    Explicitly rejects booleans (``bool``, ``np.bool_``), floating/fractional values
    (``float``, ``np.floating``, float/fractional ndarrays), NaN, Inf, and empty sequences/arrays.
    """
    if isinstance(action_native, (bool, np.bool_)):
        raise TypeError("action_native must be an integer or integer array, got bool")

    if isinstance(action_native, (int, np.integer)):
        return int(action_native)

    if isinstance(action_native, (float, np.floating, complex, np.complexfloating)):
        raise TypeError(
            f"action_native must be an integer or integer array, got {type(action_native).__name__}"
        )

    if isinstance(action_native, np.ndarray):
        if action_native.dtype == np.bool_:
            raise TypeError("action_native ndarray must not have bool dtype")
        if np.issubdtype(action_native.dtype, np.floating) or np.issubdtype(
            action_native.dtype, np.complexfloating
        ):
            if not np.all(np.isfinite(action_native)):
                raise ValueError("action_native ndarray must not contain NaN or Inf")
            raise TypeError(
                f"action_native ndarray must have integer dtype, got {action_native.dtype}"
            )
        if not np.issubdtype(action_native.dtype, np.integer):
            raise TypeError(
                f"action_native ndarray must have integer dtype, got {action_native.dtype}"
            )
        if action_native.ndim == 0:
            return int(action_native.item())
        if action_native.ndim != 1:
            raise ValueError(
                f"action_native ndarray must be 0D or 1D, got {action_native.ndim}D"
            )
        if action_native.size == 0:
            raise ValueError("action_native ndarray must not be empty")
        return [int(x) for x in action_native.tolist()]

    if isinstance(action_native, (list, tuple)):
        if not action_native:
            raise ValueError(
                f"action_native {type(action_native).__name__} must not be empty"
            )
        out: list[int] = []
        for idx, item in enumerate(action_native):
            if isinstance(item, (bool, np.bool_)):
                raise TypeError(
                    f"action_native[{idx}] must be an integer, got {type(item).__name__}"
                )
            if isinstance(item, (float, np.floating)):
                if not np.isfinite(item):
                    raise ValueError(f"action_native[{idx}] must be finite, got {item}")
                raise TypeError(
                    f"action_native[{idx}] must be an integer, got {type(item).__name__}"
                )
            if not isinstance(item, (int, np.integer)):
                raise TypeError(
                    f"action_native[{idx}] must be an integer, got {type(item).__name__}"
                )
            out.append(int(item))
        return out

    raise TypeError(
        "action_native must be int, np.integer, 1D integer list/tuple, or integer np.ndarray, "
        f"got {type(action_native).__name__}"
    )


def _validate_rgb_frame(rgb: np.ndarray) -> np.ndarray:
    """Validate an RGB uint8 HWC frame and return a contiguous read-only copy."""
    if not isinstance(rgb, np.ndarray):
        raise TypeError(f"rgb must be a numpy.ndarray, got {type(rgb).__name__}")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(
            f"rgb must have shape [H, W, 3] in RGB channel order, got shape {rgb.shape}"
        )
    if rgb.shape[0] <= 0 or rgb.shape[1] <= 0:
        raise ValueError(f"rgb height and width must be positive, got shape {rgb.shape}")
    if rgb.dtype != np.uint8:
        raise TypeError(f"rgb must have dtype uint8, got {rgb.dtype}")
    arr = np.ascontiguousarray(rgb.copy())
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class AgentObservation:
    """Agent-visible observation for the pixel-only track.

    Strictly excludes simulator state, object IDs, symbolic grids,
    environment ``info`` dictionaries, and future observations.
    """

    rgb: np.ndarray
    env_id: str
    episode_id: int
    step_id: int
    goal: str | None = None
    proprioception: np.ndarray | None = None
    channel_order: str = field(default="RGB", init=False)

    def __post_init__(self) -> None:
        validated_rgb = _validate_rgb_frame(self.rgb)
        object.__setattr__(self, "rgb", validated_rgb)
        _validate_non_empty_str(self.env_id, "env_id")
        object.__setattr__(
            self, "episode_id", _validate_int(self.episode_id, "episode_id", min_value=0)
        )
        object.__setattr__(
            self, "step_id", _validate_int(self.step_id, "step_id", min_value=0)
        )
        if self.goal is not None and not isinstance(self.goal, str):
            raise TypeError(f"goal must be str or None, got {type(self.goal).__name__}")
        if self.proprioception is not None:
            raise ValueError(
                "proprioception must remain None in the pixel-only benchmark"
            )

    def to_model_input(self, include_goal: bool = False) -> dict[str, Any]:
        """Extract only pixel-only model inputs, excluding episode/step metadata."""
        payload: dict[str, Any] = {"rgb": self.rgb}
        if include_goal:
            payload["goal"] = self.goal
        return payload


@dataclass(frozen=True)
class PrivilegedDiagnostics:
    """Diagnostic-only simulator internals isolated from the acting agent."""

    state_vector: np.ndarray | None = None
    object_annotations: list[dict[str, Any]] | None = None
    hidden_rule_id: str | None = None
    achievement_ids: list[str] | None = None


@dataclass(frozen=True)
class ResetResult:
    """Normalized environment reset result separating observation from diagnostics."""

    observation: AgentObservation
    diagnostics: PrivilegedDiagnostics | None = None


@dataclass(frozen=True)
class EnvStep:
    """Normalized environment step result with distinct terminated and truncated flags."""

    observation: AgentObservation
    reward: float
    terminated: bool
    truncated: bool
    diagnostics: PrivilegedDiagnostics | None = None
    action_repeat: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.observation, AgentObservation):
            raise TypeError("observation must be an AgentObservation")
        object.__setattr__(self, "reward", _validate_finite_number(self.reward, "reward"))
        if not isinstance(self.terminated, bool):
            raise TypeError("terminated must be a bool")
        if not isinstance(self.truncated, bool):
            raise TypeError("truncated must be a bool")
        object.__setattr__(
            self,
            "action_repeat",
            _validate_int(self.action_repeat, "action_repeat", min_value=1),
        )

    @property
    def episode_ended(self) -> bool:
        """Whether the episode ended due to termination or time-limit truncation."""
        return self.terminated or self.truncated


@dataclass(frozen=True)
class ActionSpaceSpec:
    """Runtime-queried discrete action space specification and token/native mapper."""

    space_type: str
    n: int
    start: int = 0
    action_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.space_type != "Discrete":
            raise ValueError(
                f"Only Discrete action spaces are supported in M0/M1, got {self.space_type}"
            )
        object.__setattr__(self, "n", _validate_int(self.n, "n", min_value=1))
        object.__setattr__(self, "start", _validate_int(self.start, "start"))
        if isinstance(self.action_names, (str, bytes, bytearray)) or not isinstance(
            self.action_names, Sequence
        ):
            raise TypeError(
                f"action_names must be a sequence of str, got {type(self.action_names).__name__}"
            )
        names_tuple = tuple(self.action_names)
        for idx, name in enumerate(names_tuple):
            if not isinstance(name, str):
                raise TypeError(
                    f"action_names[{idx}] must be str, got {type(name).__name__}"
                )
        if names_tuple and len(names_tuple) != self.n:
            raise ValueError(
                f"action_names length ({len(names_tuple)}) must match n ({self.n})"
            )
        object.__setattr__(self, "action_names", names_tuple)

    @classmethod
    def from_gym_space(
        cls,
        space: gym.Space[Any],
        action_names: list[str] | tuple[str, ...] | None = None,
    ) -> ActionSpaceSpec:
        """Build an ActionSpaceSpec dynamically from a Gymnasium space."""
        if not isinstance(space, gym.spaces.Discrete):
            raise TypeError(
                f"Expected gymnasium.spaces.Discrete for M0/M1, got {type(space).__name__}"
            )
        n = int(space.n)
        start = int(getattr(space, "start", 0))
        if action_names is None:
            names: Any = tuple(f"action_{i}" for i in range(n))
        else:
            names = action_names
        return cls(space_type="Discrete", n=n, start=start, action_names=names)

    def to_native(self, action_token: int) -> int:
        """Map a normalized integer token in [0, n) to the environment's native action."""
        if isinstance(action_token, bool) or not isinstance(
            action_token, (int, np.integer)
        ):
            raise TypeError(
                f"action_token must be an integer, got {type(action_token).__name__}"
            )
        token = int(action_token)
        if token < 0 or token >= self.n:
            raise ValueError(
                f"action_token {token} out of valid range [0, {self.n - 1}]"
            )
        return self.start + token

    def to_token(self, native_action: int) -> int:
        """Map a native discrete environment action to its normalized token in [0, n)."""
        if isinstance(native_action, bool) or not isinstance(
            native_action, (int, np.integer)
        ):
            raise TypeError(
                f"native_action must be an integer, got {type(native_action).__name__}"
            )
        token = int(native_action) - self.start
        if token < 0 or token >= self.n:
            raise ValueError(
                f"native_action {native_action} out of valid range [{self.start}, {self.start + self.n - 1}]"
            )
        return token

    def action_name(self, action_token: int) -> str:
        """Return the human-readable name for a normalized action token."""
        token = self.to_token(self.to_native(action_token))
        if self.action_names:
            return self.action_names[token]
        return f"action_{token}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the action space specification to plain JSON-compatible types."""
        return {
            "space_type": self.space_type,
            "n": self.n,
            "start": self.start,
            "action_names": list(self.action_names),
        }


@dataclass(frozen=True)
class TransitionRecord:
    """In-memory representation of a stored transition record."""

    schema_version: str
    preprocessing_version: str
    env_id: str
    episode_id: int
    step_id: int
    seed: int | None
    obs_rgb: np.ndarray
    next_obs_rgb: np.ndarray
    obs_frame_id: str
    next_obs_frame_id: str
    action_native: int | np.integer | list[Any] | tuple[Any, ...] | np.ndarray
    action_token: int
    action_repeat: int
    reward: float
    terminated: bool
    truncated: bool
    goal: str | None = None
    run_id: str = "default"

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.schema_version, "schema_version")
        _validate_non_empty_str(self.preprocessing_version, "preprocessing_version")
        _validate_non_empty_str(self.env_id, "env_id")
        object.__setattr__(
            self, "episode_id", _validate_int(self.episode_id, "episode_id", min_value=0)
        )
        object.__setattr__(
            self, "step_id", _validate_int(self.step_id, "step_id", min_value=0)
        )
        if self.seed is not None:
            object.__setattr__(self, "seed", _validate_int(self.seed, "seed"))
        validated_obs = _validate_rgb_frame(self.obs_rgb)
        validated_next = _validate_rgb_frame(self.next_obs_rgb)
        if validated_obs.shape != validated_next.shape:
            raise ValueError(
                f"obs_rgb shape {validated_obs.shape} must match next_obs_rgb shape {validated_next.shape}"
            )
        object.__setattr__(self, "obs_rgb", validated_obs)
        object.__setattr__(self, "next_obs_rgb", validated_next)
        _validate_non_empty_str(self.obs_frame_id, "obs_frame_id")
        _validate_non_empty_str(self.next_obs_frame_id, "next_obs_frame_id")
        normalized_action = _validate_and_serialize_action_native(self.action_native)
        immutable_action: int | tuple[int, ...] = (
            tuple(normalized_action)
            if isinstance(normalized_action, list)
            else normalized_action
        )
        object.__setattr__(self, "action_native", immutable_action)
        object.__setattr__(
            self,
            "action_token",
            _validate_int(self.action_token, "action_token", min_value=0),
        )
        object.__setattr__(
            self,
            "action_repeat",
            _validate_int(self.action_repeat, "action_repeat", min_value=1),
        )
        object.__setattr__(self, "reward", _validate_finite_number(self.reward, "reward"))
        if not isinstance(self.terminated, bool):
            raise TypeError("terminated must be a bool")
        if not isinstance(self.truncated, bool):
            raise TypeError("truncated must be a bool")
        if self.goal is not None and not isinstance(self.goal, str):
            raise TypeError(f"goal must be str or None, got {type(self.goal).__name__}")
        _validate_non_empty_str(self.run_id, "run_id")

    def metadata_dict(self) -> dict[str, Any]:
        """Return JSON-serializable transition metadata without raw pixel arrays."""
        return {
            "schema_version": self.schema_version,
            "preprocessing_version": self.preprocessing_version,
            "env_id": self.env_id,
            "run_id": self.run_id,
            "episode_id": int(self.episode_id),
            "step_id": int(self.step_id),
            "seed": None if self.seed is None else int(self.seed),
            "obs_frame_id": self.obs_frame_id,
            "next_obs_frame_id": self.next_obs_frame_id,
            "obs_shape": list(self.obs_rgb.shape),
            "obs_dtype": str(self.obs_rgb.dtype),
            "channel_order": "RGB",
            "action_native": _validate_and_serialize_action_native(self.action_native),
            "action_token": int(self.action_token),
            "action_repeat": int(self.action_repeat),
            "reward": float(self.reward),
            "terminated": bool(self.terminated),
            "truncated": bool(self.truncated),
            "goal": self.goal,
        }


@dataclass(frozen=True)
class EpisodeSummary:
    """Summary metrics recorded for a single collected episode."""

    env_id: str
    episode_id: int
    seed: int | None
    num_steps: int
    total_reward: float
    terminated: bool
    truncated: bool
    goal: str | None = None

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.env_id, "env_id")
        object.__setattr__(
            self, "episode_id", _validate_int(self.episode_id, "episode_id", min_value=0)
        )
        if self.seed is not None:
            object.__setattr__(self, "seed", _validate_int(self.seed, "seed"))
        object.__setattr__(
            self, "num_steps", _validate_int(self.num_steps, "num_steps", min_value=0)
        )
        object.__setattr__(
            self,
            "total_reward",
            _validate_finite_number(self.total_reward, "total_reward"),
        )
        if not isinstance(self.terminated, bool):
            raise TypeError("terminated must be a bool")
        if not isinstance(self.truncated, bool):
            raise TypeError("truncated must be a bool")
        if self.goal is not None and not isinstance(self.goal, str):
            raise TypeError(f"goal must be str or None, got {type(self.goal).__name__}")
