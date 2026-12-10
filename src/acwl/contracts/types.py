"""Core typed dataclasses for ACWL environment and data boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np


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
        if not isinstance(self.env_id, str) or not self.env_id:
            raise ValueError("env_id must be a non-empty string")
        if self.episode_id < 0:
            raise ValueError(f"episode_id must be >= 0, got {self.episode_id}")
        if self.step_id < 0:
            raise ValueError(f"step_id must be >= 0, got {self.step_id}")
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

    def __post_init__(self) -> None:
        if not isinstance(self.observation, AgentObservation):
            raise TypeError("observation must be an AgentObservation")
        if not np.isfinite(self.reward):
            raise ValueError(f"reward must be finite, got {self.reward}")
        if not isinstance(self.terminated, bool):
            raise TypeError("terminated must be a bool")
        if not isinstance(self.truncated, bool):
            raise TypeError("truncated must be a bool")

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
        if self.n <= 0:
            raise ValueError(f"Discrete action count n must be positive, got {self.n}")
        if self.action_names and len(self.action_names) != self.n:
            raise ValueError(
                f"action_names length ({len(self.action_names)}) must match n ({self.n})"
            )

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
            names = tuple(f"action_{i}" for i in range(n))
        else:
            names = tuple(str(name) for name in action_names)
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
    action_native: int
    action_token: int
    action_repeat: int
    reward: float
    terminated: bool
    truncated: bool
    goal: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "obs_rgb", _validate_rgb_frame(self.obs_rgb))
        object.__setattr__(self, "next_obs_rgb", _validate_rgb_frame(self.next_obs_rgb))
        if not np.isfinite(self.reward):
            raise ValueError(f"reward must be finite, got {self.reward}")
        if self.action_repeat < 1:
            raise ValueError(f"action_repeat must be >= 1, got {self.action_repeat}")

    def metadata_dict(self) -> dict[str, Any]:
        """Return JSON-serializable transition metadata without raw pixel arrays."""
        return {
            "schema_version": self.schema_version,
            "preprocessing_version": self.preprocessing_version,
            "env_id": self.env_id,
            "episode_id": int(self.episode_id),
            "step_id": int(self.step_id),
            "seed": None if self.seed is None else int(self.seed),
            "obs_frame_id": self.obs_frame_id,
            "next_obs_frame_id": self.next_obs_frame_id,
            "obs_shape": list(self.obs_rgb.shape),
            "obs_dtype": str(self.obs_rgb.dtype),
            "channel_order": "RGB",
            "action_native": int(self.action_native),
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
