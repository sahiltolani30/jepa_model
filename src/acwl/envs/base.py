"""Normalized Gymnasium boundary and compatibility wrappers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import gymnasium as gym
import numpy as np

from acwl.contracts.types import (
    ActionSpaceSpec,
    AgentObservation,
    EnvStep,
    PrivilegedDiagnostics,
    ResetResult,
)


class LegacyGymCompatibilityWrapper(gym.Env[Any, Any]):
    """Adapt a legacy 4-tuple Gym environment to the 5-tuple Gymnasium API.

    Maps ``(obs, reward, done, info)`` to
    ``(obs, reward, terminated, truncated, info)`` without conflating true
    terminal transitions and time-limit truncations.
    """

    def __init__(self, legacy_env: Any) -> None:
        super().__init__()
        self._legacy_env = legacy_env
        if hasattr(legacy_env, "observation_space"):
            self.observation_space = legacy_env.observation_space
        if hasattr(legacy_env, "action_space"):
            self.action_space = legacy_env.action_space
        if hasattr(legacy_env, "metadata"):
            self.metadata = legacy_env.metadata
        self.render_mode = getattr(legacy_env, "render_mode", None)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if seed is not None and hasattr(self._legacy_env, "seed"):
            self._legacy_env.seed(seed)
        result = self._legacy_env.reset()
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
            return result[0], dict(result[1])
        return result, {}

    def step(
        self,
        action: Any,
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, done, info = self._legacy_env.step(action)
        info_dict = dict(info) if info is not None else {}
        truncated = bool(info_dict.get("TimeLimit.truncated", False))
        terminated = bool(done and not truncated)
        return obs, float(reward), terminated, truncated, info_dict

    def render(self) -> Any:
        return self._legacy_env.render()

    def close(self) -> None:
        if hasattr(self._legacy_env, "close"):
            self._legacy_env.close()


class GymnasiumPixelAdapter(ABC):
    """Base adapter normalizing Gymnasium environments to pixel-only ACWL contracts."""

    def __init__(
        self,
        env: gym.Env[Any, Any],
        env_id: str,
        *,
        include_goal: bool = False,
        collect_diagnostics: bool = False,
        action_repeat: int = 1,
    ) -> None:
        if action_repeat < 1:
            raise ValueError(f"action_repeat must be >= 1, got {action_repeat}")
        self._env = env
        self._env_id = env_id
        self._include_goal = include_goal
        self._collect_diagnostics = collect_diagnostics
        self._action_repeat = action_repeat
        self._action_space_spec = self._build_action_space_spec(env)
        self._episode_id = -1
        self._step_id = 0
        self._episode_active = False
        self._episode_ended = False
        self._last_seed: int | None = None

    @property
    def env_id(self) -> str:
        return self._env_id

    @property
    def action_space_spec(self) -> ActionSpaceSpec:
        return self._action_space_spec

    @property
    def action_repeat(self) -> int:
        return self._action_repeat

    @property
    def include_goal(self) -> bool:
        return self._include_goal

    @property
    def collect_diagnostics(self) -> bool:
        return self._collect_diagnostics

    @property
    def current_episode_id(self) -> int:
        return self._episode_id

    @property
    def current_step_id(self) -> int:
        return self._step_id

    @property
    def last_seed(self) -> int | None:
        return self._last_seed

    def _build_action_space_spec(self, env: gym.Env[Any, Any]) -> ActionSpaceSpec:
        """Query the environment's actual action_space at runtime."""
        return ActionSpaceSpec.from_gym_space(env.action_space)

    @abstractmethod
    def _extract_rgb(
        self,
        raw_obs: Any,
        info: dict[str, Any],
        *,
        is_final_step: bool,
    ) -> np.ndarray:
        """Extract a uint8 [H, W, 3] RGB frame from the environment."""

    def _extract_goal(self, raw_obs: Any) -> str | None:
        """Optionally extract an externally specified task goal string."""
        return None

    def _extract_diagnostics(
        self,
        raw_obs: Any,
        info: dict[str, Any],
    ) -> PrivilegedDiagnostics | None:
        """Extract diagnostic-only simulator internals (never exposed to agent)."""
        return None

    def _make_observation(
        self,
        raw_obs: Any,
        info: dict[str, Any],
        *,
        is_final_step: bool,
    ) -> AgentObservation:
        rgb = self._extract_rgb(raw_obs, info, is_final_step=is_final_step)
        goal = self._extract_goal(raw_obs) if self._include_goal else None
        return AgentObservation(
            rgb=rgb,
            env_id=self._env_id,
            episode_id=self._episode_id,
            step_id=self._step_id,
            goal=goal,
            proprioception=None,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        episode_id: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> ResetResult:
        """Reset the environment and return the initial pixel-only observation."""
        self._episode_id = self._episode_id + 1 if episode_id is None else int(episode_id)
        self._step_id = 0
        self._last_seed = seed
        raw_obs, info = self._env.reset(seed=seed, options=options)
        info_dict = dict(info) if info is not None else {}

        self._episode_active = True
        self._episode_ended = False

        observation = self._make_observation(raw_obs, info_dict, is_final_step=False)
        diagnostics = (
            self._extract_diagnostics(raw_obs, info_dict)
            if self._collect_diagnostics
            else None
        )
        return ResetResult(observation=observation, diagnostics=diagnostics)

    def step(self, action_token: int) -> EnvStep:
        """Execute one normalized action token (with optional action repeat)."""
        if not self._episode_active:
            raise RuntimeError("Cannot call step() before reset().")
        if self._episode_ended:
            raise RuntimeError(
                "Episode has already terminated or truncated; call reset() before stepping again."
            )

        native_action = self._action_space_spec.to_native(action_token)
        if not self._env.action_space.contains(native_action):
            raise ValueError(
                f"Native action {native_action!r} is not contained in env.action_space"
            )

        total_reward = 0.0
        terminated = False
        truncated = False
        raw_obs: Any = None
        info_dict: dict[str, Any] = {}

        for _ in range(self._action_repeat):
            raw_obs, reward, step_term, step_trunc, info = self._env.step(native_action)
            total_reward += float(reward)
            terminated = bool(step_term)
            truncated = bool(step_trunc)
            info_dict = dict(info) if info is not None else {}
            if terminated or truncated:
                break

        # Preserve final pre-reset observation if an underlying autoreset wrapper fired.
        is_final_step = terminated or truncated
        final_obs = raw_obs
        final_info = info_dict
        if is_final_step and "final_observation" in info_dict and info_dict["final_observation"] is not None:
            final_obs = info_dict["final_observation"]
            if isinstance(info_dict.get("final_info"), dict):
                final_info = dict(info_dict["final_info"])

        self._step_id += 1
        self._episode_ended = is_final_step

        observation = self._make_observation(
            final_obs, final_info, is_final_step=is_final_step
        )
        diagnostics = (
            self._extract_diagnostics(final_obs, final_info)
            if self._collect_diagnostics
            else None
        )
        return EnvStep(
            observation=observation,
            reward=total_reward,
            terminated=terminated,
            truncated=truncated,
            diagnostics=diagnostics,
        )

    def close(self) -> None:
        """Close the underlying Gymnasium environment."""
        self._env.close()
