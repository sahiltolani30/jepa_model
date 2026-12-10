"""Pixel-only MiniGrid adapter isolating symbolic grid state from AgentObservation."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import minigrid  # noqa: F401  # Registers MiniGrid environments with Gymnasium
import numpy as np

from acwl.contracts.types import ActionSpaceSpec, PrivilegedDiagnostics
from acwl.envs.base import GymnasiumPixelAdapter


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
    ) -> None:
        kwargs = dict(env_kwargs) if env_kwargs else {}
        if max_steps is not None:
            kwargs["max_steps"] = int(max_steps)
        env = gym.make(env_id, render_mode="rgb_array", **kwargs)
        super().__init__(
            env,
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
    ) -> np.ndarray:
        if is_final_step and isinstance(info.get("final_rgb"), np.ndarray):
            return info["final_rgb"]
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
    ) -> PrivilegedDiagnostics | None:
        unwrapped = getattr(self._env, "unwrapped", self._env)
        agent_pos = getattr(unwrapped, "agent_pos", None)
        agent_dir = getattr(unwrapped, "agent_dir", None)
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

        annotations: list[dict[str, Any]] | None = None
        if isinstance(raw_obs, dict) and isinstance(raw_obs.get("image"), np.ndarray):
            symbolic = raw_obs["image"]
            non_empty = np.argwhere(symbolic[:, :, 0] > 1)
            annotations = [
                {
                    "local_pos": [int(r), int(c)],
                    "object_id": int(symbolic[r, c, 0]),
                    "color_id": int(symbolic[r, c, 1]),
                    "state_id": int(symbolic[r, c, 2]),
                }
                for r, c in non_empty
            ]

        return PrivilegedDiagnostics(
            state_vector=state_vector,
            object_annotations=annotations,
        )
