"""Pixel-only MiniGrid adapter isolating symbolic grid state from AgentObservation."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import minigrid  # noqa: F401  # Registers MiniGrid environments with Gymnasium
import numpy as np

from acwl.contracts.types import ActionSpaceSpec, PrivilegedDiagnostics
from acwl.envs.base import GymnasiumPixelAdapter, _validate_adapter_int


def _is_rgb_ndarray(value: Any) -> bool:
    return (
        isinstance(value, np.ndarray)
        and value.ndim == 3
        and value.shape[2] == 3
        and value.dtype == np.uint8
    )


def _extract_minigrid_annotations(raw_obs: Any) -> list[dict[str, Any]] | None:
    if isinstance(raw_obs, dict) and isinstance(raw_obs.get("image"), np.ndarray):
        symbolic = raw_obs["image"]
        non_empty = np.argwhere(symbolic[:, :, 0] > 1)
        return [
            {
                "local_pos": [int(r), int(c)],
                "object_id": int(symbolic[r, c, 0]),
                "color_id": int(symbolic[r, c, 1]),
                "state_id": int(symbolic[r, c, 2]),
            }
            for r, c in non_empty
        ]
    return None


class MiniGridPixelAdapter(GymnasiumPixelAdapter):
    """Gymnasium adapter for MiniGrid tasks using ``render_mode='rgb_array'``.

    Structured MiniGrid fields (``observation['image']``, ``observation['direction']``,
    and internal grid objects) are never placed into ``AgentObservation``.
    """

    def __init__(
        self,
        env_id: str = "MiniGrid-DoorKey-5x5-v0",
        *,
        max_steps: int | None = None,
        include_goal: bool = False,
        collect_diagnostics: bool = False,
        action_repeat: int = 1,
        env_kwargs: dict[str, Any] | None = None,
        env: gym.Env[Any, Any] | None = None,
    ) -> None:
        if env_kwargs is not None and "render_mode" in env_kwargs:
            raise ValueError(
                "env_kwargs must not specify 'render_mode'; MiniGridPixelAdapter requires render_mode='rgb_array'."
            )
        if env is not None:
            if max_steps is not None or env_kwargs is not None:
                raise ValueError(
                    "Cannot specify 'max_steps' or 'env_kwargs' when passing an explicit 'env' instance."
                )
            render_mode = getattr(env, "render_mode", None)
            if render_mode != "rgb_array":
                raise ValueError(
                    f"Injected env must have render_mode='rgb_array', got {render_mode!r}."
                )
            target_env = env
        else:
            kwargs = dict(env_kwargs) if env_kwargs else {}
            if max_steps is not None:
                kwargs["max_steps"] = _validate_adapter_int(
                    max_steps, "max_steps", min_value=1
                )
            target_env = gym.make(env_id, render_mode="rgb_array", **kwargs)
        super().__init__(
            target_env,
            env_id=env_id,
            include_goal=include_goal,
            collect_diagnostics=collect_diagnostics,
            action_repeat=action_repeat,
        )

    def _build_action_space_spec(self, env: gym.Env[Any, Any]) -> ActionSpaceSpec:
        """Query MiniGrid's actual action_space and optional action enum names at runtime."""
        action_names: tuple[str, ...] | None = None
        unwrapped = getattr(env, "unwrapped", env)
        actions_enum = getattr(unwrapped, "actions", None)
        if actions_enum is not None and isinstance(env.action_space, gym.spaces.Discrete):
            try:
                ordered = sorted(actions_enum, key=lambda item: int(item.value))
                if len(ordered) == int(env.action_space.n):
                    action_names = tuple(str(item.name) for item in ordered)
            except Exception:
                action_names = None
        return ActionSpaceSpec.from_gym_space(env.action_space, action_names=action_names)

    def _extract_rgb(
        self,
        raw_obs: Any,
        info: dict[str, Any],
        *,
        is_final_step: bool,
        outer_info: dict[str, Any] | None = None,
        autoreset_detected: bool = False,
    ) -> np.ndarray:
        outer_rgb = outer_info.get("final_rgb") if isinstance(outer_info, dict) else None
        info_rgb = info.get("final_rgb")
        if is_final_step and autoreset_detected:
            if _is_rgb_ndarray(outer_rgb):
                return outer_rgb
            if _is_rgb_ndarray(info_rgb):
                return info_rgb
            if _is_rgb_ndarray(raw_obs):
                return raw_obs
            raise RuntimeError(
                "Same-step autoreset detected in MiniGridPixelAdapter without 'final_rgb' "
                "or an RGB 'final_observation'; wrap the inner environment with "
                "CapturePreResetWrapper to prevent leaking post-reset frames."
            )

        if is_final_step:
            if _is_rgb_ndarray(outer_rgb):
                return outer_rgb
            if _is_rgb_ndarray(info_rgb):
                return info_rgb

        frame = self._env.render()
        if not isinstance(frame, np.ndarray):
            raise RuntimeError(
                f"MiniGrid render() must return an RGB numpy.ndarray, got {type(frame).__name__}"
            )
        return frame

    def _extract_goal(self, raw_obs: Any) -> str | None:
        if isinstance(raw_obs, dict) and isinstance(raw_obs.get("mission"), str):
            return raw_obs["mission"]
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
        if is_final_step and autoreset_detected:
            final_diag = (
                outer_info.get("final_diagnostics")
                if isinstance(outer_info, dict)
                else None
            )
            if final_diag is None:
                final_diag = info.get("final_diagnostics")
            if isinstance(final_diag, PrivilegedDiagnostics):
                return final_diag

            diag_dict = final_diag if isinstance(final_diag, dict) else {}
            raw_state_vec = diag_dict.get("state_vector")
            if raw_state_vec is not None:
                state_vector: np.ndarray | None = np.array(
                    raw_state_vec, dtype=np.float32, copy=True
                )
            else:
                agent_pos = diag_dict.get("agent_pos")
                if agent_pos is None:
                    agent_pos = info.get("agent_pos")
                agent_dir = diag_dict.get("agent_dir")
                if agent_dir is None:
                    agent_dir = info.get("agent_dir")
                if agent_dir is None and isinstance(raw_obs, dict):
                    agent_dir = raw_obs.get("direction")

                state_items: list[float] = []
                if agent_pos is not None:
                    state_items.extend([float(agent_pos[0]), float(agent_pos[1])])
                if agent_dir is not None:
                    state_items.append(float(agent_dir))
                state_vector = (
                    np.array(state_items, dtype=np.float32) if state_items else None
                )

            annotations = diag_dict.get("object_annotations")
            if annotations is None:
                annotations = info.get("object_annotations")
            if annotations is None:
                annotations = _extract_minigrid_annotations(raw_obs)

            return PrivilegedDiagnostics(
                state_vector=state_vector,
                object_annotations=annotations,
                hidden_rule_id=diag_dict.get("hidden_rule_id", info.get("hidden_rule_id")),
                achievement_ids=diag_dict.get("achievement_ids", info.get("achievement_ids")),
            )

        unwrapped = getattr(self._env, "unwrapped", self._env)
        agent_pos = getattr(unwrapped, "agent_pos", None)
        agent_dir = getattr(unwrapped, "agent_dir", None)
        if agent_dir is None and isinstance(raw_obs, dict):
            agent_dir = raw_obs.get("direction")

        state_items = []
        if agent_pos is not None:
            state_items.extend([float(agent_pos[0]), float(agent_pos[1])])
        if agent_dir is not None:
            state_items.append(float(agent_dir))
        state_vector = (
            np.array(state_items, dtype=np.float32) if state_items else None
        )
        annotations = _extract_minigrid_annotations(raw_obs)

        return PrivilegedDiagnostics(
            state_vector=state_vector,
            object_annotations=annotations,
        )
