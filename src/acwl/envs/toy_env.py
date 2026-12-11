"""Deterministic toy visual grid environment for M0 unit and integration tests."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from acwl.contracts.types import ActionSpaceSpec, PrivilegedDiagnostics
from acwl.envs.base import GymnasiumPixelAdapter, _validate_adapter_int

_ACTION_DELTAS: dict[int, tuple[int, int]] = {
    0: (-1, 0),  # up
    1: (0, 1),   # right
    2: (1, 0),   # down
    3: (0, -1),  # left
}
_ACTION_NAMES = ("up", "right", "down", "left")

_BG_RGB = np.array([20, 24, 32], dtype=np.uint8)
_WALL_RGB = np.array([110, 110, 120], dtype=np.uint8)
_GOAL_RGB = np.array([40, 210, 90], dtype=np.uint8)
_AGENT_RGB = np.array([235, 75, 65], dtype=np.uint8)


class DeterministicToyEnv(gym.Env[np.ndarray, int]):
    """Small deterministic grid environment rendering uint8 RGB frames.

    Designed for fast tests of Gymnasium semantics, deterministic replay,
    terminated vs. truncated boundaries, and privileged-state isolation.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        *,
        grid_size: int = 5,
        max_steps: int = 25,
        cell_px: int = 8,
        randomize_goal: bool = False,
        render_mode: str = "rgb_array",
    ) -> None:
        super().__init__()
        grid_size = _validate_adapter_int(grid_size, "grid_size", min_value=3)
        max_steps = _validate_adapter_int(max_steps, "max_steps", min_value=1)
        cell_px = _validate_adapter_int(cell_px, "cell_px", min_value=1)
        if not isinstance(randomize_goal, bool):
            raise TypeError(
                f"randomize_goal must be a bool, got {type(randomize_goal).__name__}"
            )
        if render_mode != "rgb_array":
            raise ValueError(f"Only render_mode='rgb_array' is supported, got {render_mode}")

        self.grid_size = grid_size
        self.max_steps = max_steps
        self.cell_px = cell_px
        self.randomize_goal = randomize_goal
        self.render_mode = render_mode

        img_size = grid_size * cell_px
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(img_size, img_size, 3), dtype=np.uint8
        )
        self.action_space = spaces.Discrete(4)

        self._agent_pos: tuple[int, int] = (0, 0)
        self._goal_pos: tuple[int, int] = (grid_size - 1, grid_size - 1)
        self._wall_pos: tuple[int, int] = (grid_size // 2, grid_size // 2)
        self._step_count: int = 0
        self._hidden_rule_id: str = "toy_grid_reach_goal_v1"

    def _build_info(self) -> dict[str, Any]:
        return {
            "privileged": {
                "state_vector": np.array(
                    [
                        self._agent_pos[0],
                        self._agent_pos[1],
                        self._goal_pos[0],
                        self._goal_pos[1],
                        self._step_count,
                    ],
                    dtype=np.int64,
                ),
                "object_annotations": [
                    {"kind": "agent", "pos": list(self._agent_pos)},
                    {"kind": "goal", "pos": list(self._goal_pos)},
                    {"kind": "wall", "pos": list(self._wall_pos)},
                ],
                "hidden_rule_id": self._hidden_rule_id,
            }
        }

    def _render_frame(self) -> np.ndarray:
        img_size = self.grid_size * self.cell_px
        frame = np.empty((img_size, img_size, 3), dtype=np.uint8)
        frame[:, :] = _BG_RGB

        def _paint(pos: tuple[int, int], color: np.ndarray) -> None:
            r0 = pos[0] * self.cell_px
            c0 = pos[1] * self.cell_px
            frame[r0 : r0 + self.cell_px, c0 : c0 + self.cell_px] = color

        _paint(self._wall_pos, _WALL_RGB)
        _paint(self._goal_pos, _GOAL_RGB)
        _paint(self._agent_pos, _AGENT_RGB)
        return frame

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._agent_pos = (0, 0)
        self._wall_pos = (self.grid_size // 2, self.grid_size // 2)
        if self.randomize_goal:
            candidates = [
                (r, c)
                for r in range(self.grid_size)
                for c in range(self.grid_size)
                if (r, c) not in {self._agent_pos, self._wall_pos}
            ]
            idx = int(self.np_random.integers(0, len(candidates)))
            self._goal_pos = candidates[idx]
        else:
            self._goal_pos = (self.grid_size - 1, self.grid_size - 1)
        self._step_count = 0
        return self._render_frame(), self._build_info()

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = int(action)
        if not self.action_space.contains(act):
            raise ValueError(f"Invalid action {action!r} for {self.action_space}")

        dr, dc = _ACTION_DELTAS[act]
        nr = max(0, min(self.grid_size - 1, self._agent_pos[0] + dr))
        nc = max(0, min(self.grid_size - 1, self._agent_pos[1] + dc))
        if (nr, nc) != self._wall_pos:
            self._agent_pos = (nr, nc)

        self._step_count += 1
        terminated = bool(self._agent_pos == self._goal_pos)
        truncated = bool((not terminated) and (self._step_count >= self.max_steps))
        reward = 1.0 if terminated else -0.01
        return self._render_frame(), reward, terminated, truncated, self._build_info()

    def render(self) -> np.ndarray:
        return self._render_frame()


def _has_explicit_render_mode(env: gym.Env[Any, Any]) -> bool:
    """Return True if an env (or wrapped env) defines render_mode outside gym.Env defaults."""
    visited: set[int] = set()
    curr: Any = env
    while curr is not None and id(curr) not in visited:
        visited.add(id(curr))
        if "render_mode" in getattr(curr, "__dict__", {}):
            return True
        for cls in type(curr).__mro__:
            if cls in (gym.Env, gym.Wrapper, object):
                continue
            if "render_mode" in cls.__dict__:
                return True
        curr = getattr(curr, "env", None)
    return False


class ToyEnvAdapter(GymnasiumPixelAdapter):
    """Normalized pixel-only adapter for DeterministicToyEnv."""

    def __init__(
        self,
        *,
        env_id: str = "acwl/DeterministicToy-v0",
        grid_size: int | None = None,
        max_steps: int | None = None,
        cell_px: int | None = None,
        randomize_goal: bool | None = None,
        include_goal: bool = False,
        collect_diagnostics: bool = False,
        action_repeat: int = 1,
        env: gym.Env[Any, Any] | None = None,
    ) -> None:
        if env is not None:
            if any(
                param is not None
                for param in (grid_size, max_steps, cell_px, randomize_goal)
            ):
                raise ValueError(
                    "Cannot specify 'grid_size', 'max_steps', 'cell_px', or 'randomize_goal' "
                    "when passing an explicit 'env' instance."
                )
            if _has_explicit_render_mode(env):
                render_mode = getattr(env, "render_mode", None)
                if render_mode != "rgb_array":
                    raise ValueError(
                        f"Injected env must have render_mode='rgb_array', got {render_mode!r}."
                    )
            target_env = env
        else:
            target_env = DeterministicToyEnv(
                grid_size=5 if grid_size is None else grid_size,
                max_steps=25 if max_steps is None else max_steps,
                cell_px=8 if cell_px is None else cell_px,
                randomize_goal=False if randomize_goal is None else randomize_goal,
                render_mode="rgb_array",
            )
        super().__init__(
            target_env,
            env_id=env_id,
            include_goal=include_goal,
            collect_diagnostics=collect_diagnostics,
            action_repeat=action_repeat,
        )

    def _build_action_space_spec(self, env: gym.Env[Any, Any]) -> ActionSpaceSpec:
        if isinstance(env.action_space, gym.spaces.Discrete) and int(env.action_space.n) == len(_ACTION_NAMES):
            return ActionSpaceSpec.from_gym_space(
                env.action_space, action_names=_ACTION_NAMES
            )
        return ActionSpaceSpec.from_gym_space(env.action_space)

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
        if is_final_step:
            if isinstance(outer_rgb, np.ndarray):
                return outer_rgb
            if isinstance(info_rgb, np.ndarray):
                return info_rgb
        if isinstance(raw_obs, np.ndarray):
            return raw_obs
        if is_final_step and autoreset_detected:
            raise RuntimeError(
                "Same-step autoreset detected in ToyEnvAdapter without 'final_rgb' "
                "or an RGB 'final_observation'."
            )
        rendered = self._env.render()
        if not isinstance(rendered, np.ndarray):
            raise TypeError(f"Expected ndarray RGB frame, got {type(rendered).__name__}")
        return rendered

    def _extract_goal(self, raw_obs: Any) -> str | None:
        return "reach the green goal cell"

    def _extract_diagnostics(
        self,
        raw_obs: Any,
        info: dict[str, Any],
        *,
        is_final_step: bool = False,
        outer_info: dict[str, Any] | None = None,
        autoreset_detected: bool = False,
    ) -> PrivilegedDiagnostics | None:
        if is_final_step:
            final_diag = (
                outer_info.get("final_diagnostics")
                if isinstance(outer_info, dict)
                else None
            )
            if final_diag is None:
                final_diag = info.get("final_diagnostics")
            if isinstance(final_diag, PrivilegedDiagnostics):
                return final_diag
            if isinstance(final_diag, dict):
                if isinstance(final_diag.get("privileged"), dict):
                    priv = final_diag["privileged"]
                    state_vec = priv.get("state_vector")
                    return PrivilegedDiagnostics(
                        state_vector=None
                        if state_vec is None
                        else np.array(state_vec, copy=True),
                        object_annotations=priv.get("object_annotations"),
                        hidden_rule_id=priv.get("hidden_rule_id"),
                    )
                if any(
                    k in final_diag
                    for k in ("state_vector", "object_annotations", "hidden_rule_id")
                ):
                    state_vec = final_diag.get("state_vector")
                    return PrivilegedDiagnostics(
                        state_vector=None
                        if state_vec is None
                        else np.array(state_vec, copy=True),
                        object_annotations=final_diag.get("object_annotations"),
                        hidden_rule_id=final_diag.get("hidden_rule_id"),
                    )

        priv = info.get("privileged")
        if not isinstance(priv, dict):
            return None
        state_vec = priv.get("state_vector")
        return PrivilegedDiagnostics(
            state_vector=None if state_vec is None else np.array(state_vec, copy=True),
            object_annotations=priv.get("object_annotations"),
            hidden_rule_id=priv.get("hidden_rule_id"),
        )
