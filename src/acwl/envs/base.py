"""Normalized Gymnasium boundary and compatibility wrappers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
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


def _validate_adapter_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    int_val = int(value)
    if min_value is not None and int_val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {int_val}")
    return int_val


class CapturePreResetWrapper(gym.Wrapper[Any, Any, Any, Any]):
    """Capture pre-reset rendered RGB frame and optional diagnostics before same-step autoreset."""

    def __init__(
        self,
        env: gym.Env[Any, Any],
        *,
        capture_diagnostics: bool = True,
        diagnostics_fn: Callable[[Any, dict[str, Any], gym.Env[Any, Any]], Any] | None = None,
    ) -> None:
        super().__init__(env)
        if not isinstance(capture_diagnostics, bool):
            raise TypeError(
                f"capture_diagnostics must be a bool, got {type(capture_diagnostics).__name__}"
            )
        self._capture_diagnostics = capture_diagnostics
        self._diagnostics_fn = diagnostics_fn

    def _capture_final_diagnostics(
        self,
        obs: Any,
        info: dict[str, Any],
    ) -> dict[str, Any] | None:
        if self._diagnostics_fn is not None:
            return self._diagnostics_fn(obs, info, self.env)

        diag: dict[str, Any] = {}
        unwrapped = getattr(self.env, "unwrapped", self.env)
        agent_pos = getattr(unwrapped, "agent_pos", None)
        agent_dir = getattr(unwrapped, "agent_dir", None)
        if agent_dir is None and isinstance(obs, dict):
            agent_dir = obs.get("direction")

        state_items: list[float] = []
        if agent_pos is not None:
            diag["agent_pos"] = [float(agent_pos[0]), float(agent_pos[1])]
            state_items.extend([float(agent_pos[0]), float(agent_pos[1])])
        if agent_dir is not None:
            diag["agent_dir"] = int(agent_dir)
            state_items.append(float(agent_dir))
        if state_items:
            diag["state_vector"] = np.array(state_items, dtype=np.float32)

        if isinstance(obs, dict) and isinstance(obs.get("image"), np.ndarray):
            symbolic = obs["image"]
            non_empty = np.argwhere(symbolic[:, :, 0] > 1)
            diag["object_annotations"] = [
                {
                    "local_pos": [int(r), int(c)],
                    "object_id": int(symbolic[r, c, 0]),
                    "color_id": int(symbolic[r, c, 1]),
                    "state_id": int(symbolic[r, c, 2]),
                }
                for r, c in non_empty
            ]

        priv = info.get("privileged")
        if isinstance(priv, dict):
            diag["privileged"] = {
                k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
                for k, v in priv.items()
            }
        return diag if diag else None

    def step(
        self,
        action: Any,
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        info_dict = dict(info) if info is not None else {}
        if terminated or truncated:
            # Detect incorrect wrapper ordering: an inner autoreset wrapper already
            # reset the environment and populated final_observation/final_info.
            if "final_observation" in info_dict or "final_info" in info_dict:
                raise RuntimeError(
                    "CapturePreResetWrapper detected post-reset keys "
                    "('final_observation'/'final_info') from an inner wrapper; "
                    "CapturePreResetWrapper must wrap the environment underneath "
                    "(before) any same-step autoreset wrapper."
                )

            # Never overwrite an already-captured valid final_rgb frame.
            if "final_rgb" not in info_dict:
                frame = self.env.render()
                if isinstance(frame, np.ndarray):
                    info_dict["final_rgb"] = np.ascontiguousarray(frame.copy())
                elif (
                    isinstance(obs, np.ndarray)
                    and obs.ndim == 3
                    and obs.shape[2] == 3
                    and obs.dtype == np.uint8
                ):
                    info_dict["final_rgb"] = np.ascontiguousarray(obs.copy())

            if self._capture_diagnostics and "final_diagnostics" not in info_dict:
                final_diag = self._capture_final_diagnostics(obs, info_dict)
                if final_diag is not None:
                    info_dict["final_diagnostics"] = final_diag

        return obs, float(reward), bool(terminated), bool(truncated), info_dict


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
        if not isinstance(env_id, str) or not env_id:
            raise ValueError("env_id must be a non-empty string")
        if not isinstance(include_goal, bool):
            raise TypeError(
                f"include_goal must be a bool, got {type(include_goal).__name__}"
            )
        if not isinstance(collect_diagnostics, bool):
            raise TypeError(
                f"collect_diagnostics must be a bool, got {type(collect_diagnostics).__name__}"
            )
        validated_repeat = _validate_adapter_int(
            action_repeat, "action_repeat", min_value=1
        )
        self._env = env
        self._env_id = env_id
        self._include_goal = include_goal
        self._collect_diagnostics = collect_diagnostics
        self._action_repeat = validated_repeat
        self._action_space_spec = self._build_action_space_spec(env)
        self._episode_id = -1
        self._step_id = 0
        self._episode_active = False
        self._episode_ended = False
        self._last_seed: int | None = None
        self._current_goal: str | None = None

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
        outer_info: dict[str, Any] | None = None,
        autoreset_detected: bool = False,
    ) -> np.ndarray:
        """Extract a uint8 [H, W, 3] RGB frame from the environment."""

    def _extract_goal(self, raw_obs: Any) -> str | None:
        """Optionally extract an externally specified task goal string."""
        return None

    def _extract_diagnostics(
        self,
        raw_obs: Any,
        info: dict[str, Any],
        *,
        is_final_step: bool = False,
        outer_info: dict[str, Any] | None = None,
        autoreset_detected: bool = False,
    ) -> PrivilegedDiagnostics | None:
        """Extract diagnostic-only simulator internals (never exposed to agent)."""
        return None

    def _make_observation(
        self,
        raw_obs: Any,
        info: dict[str, Any],
        *,
        is_final_step: bool,
        outer_info: dict[str, Any] | None = None,
        autoreset_detected: bool = False,
    ) -> AgentObservation:
        rgb = self._extract_rgb(
            raw_obs,
            info,
            is_final_step=is_final_step,
            outer_info=outer_info,
            autoreset_detected=autoreset_detected,
        )
        goal = self._extract_goal(raw_obs) if self._include_goal else None
        if self._include_goal and goal is None and autoreset_detected and raw_obs is None:
            for key in ("mission", "goal"):
                candidate = info.get(key)
                if isinstance(candidate, str):
                    goal = candidate
                    break
            if goal is None:
                goal = self._current_goal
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
        validated_seed = (
            None if seed is None else _validate_adapter_int(seed, "seed")
        )
        next_episode_id = (
            self._episode_id + 1
            if episode_id is None
            else _validate_adapter_int(episode_id, "episode_id", min_value=0)
        )
        self._episode_id = next_episode_id
        self._step_id = 0
        self._last_seed = validated_seed
        raw_obs, info = self._env.reset(seed=validated_seed, options=options)
        info_dict = dict(info) if info is not None else {}

        self._episode_active = True
        self._episode_ended = False
        self._current_goal = None

        observation = self._make_observation(
            raw_obs,
            info_dict,
            is_final_step=False,
            outer_info=info_dict,
            autoreset_detected=False,
        )
        self._current_goal = observation.goal
        diagnostics = (
            self._extract_diagnostics(
                raw_obs,
                info_dict,
                is_final_step=False,
                outer_info=info_dict,
                autoreset_detected=False,
            )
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
        executed_steps = 0

        for _ in range(self._action_repeat):
            raw_obs, reward, step_term, step_trunc, info = self._env.step(native_action)
            executed_steps += 1
            total_reward += float(reward)
            terminated = bool(step_term)
            truncated = bool(step_trunc)
            info_dict = dict(info) if info is not None else {}
            if terminated or truncated:
                break

        # Preserve both outer_info (final_rgb/final_diagnostics) and final_info on same-step autoreset.
        is_final_step = terminated or truncated
        outer_info = info_dict
        autoreset_detected = is_final_step and (
            "final_observation" in outer_info or "final_info" in outer_info
        )
        if autoreset_detected:
            final_obs = outer_info.get("final_observation")
            raw_final_info = outer_info.get("final_info")
            final_info = (
                dict(raw_final_info)
                if isinstance(raw_final_info, dict)
                else outer_info
            )
        else:
            final_obs = raw_obs
            final_info = outer_info

        self._step_id += 1
        self._episode_ended = is_final_step

        observation = self._make_observation(
            final_obs,
            final_info,
            is_final_step=is_final_step,
            outer_info=outer_info,
            autoreset_detected=autoreset_detected,
        )
        if self._include_goal and not autoreset_detected and observation.goal is not None:
            self._current_goal = observation.goal
        diagnostics = (
            self._extract_diagnostics(
                final_obs,
                final_info,
                is_final_step=is_final_step,
                outer_info=outer_info,
                autoreset_detected=autoreset_detected,
            )
            if self._collect_diagnostics
            else None
        )
        return EnvStep(
            observation=observation,
            reward=total_reward,
            terminated=terminated,
            truncated=truncated,
            diagnostics=diagnostics,
            action_repeat=executed_steps,
        )

    def close(self) -> None:
        """Close the underlying Gymnasium environment."""
        self._env.close()
