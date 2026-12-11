"""Baseline random agent operating strictly on AgentObservation."""

from __future__ import annotations

import numpy as np

from acwl.contracts.types import ActionSpaceSpec, AgentObservation
from acwl.contracts.validation import assert_no_privileged_leakage


class RandomAgent:
    """Uniform random discrete-action agent consuming only AgentObservation."""

    def __init__(
        self,
        action_space_spec: ActionSpaceSpec,
        *,
        seed: int = 0,
        include_goal: bool = False,
    ) -> None:
        if not isinstance(action_space_spec, ActionSpaceSpec):
            raise TypeError(
                f"Expected ActionSpaceSpec, got {type(action_space_spec).__name__}"
            )
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
        seed_val = int(seed)
        if seed_val < 0:
            raise ValueError(f"seed must be >= 0, got {seed_val}")
        if not isinstance(include_goal, bool):
            raise TypeError(
                f"include_goal must be a bool, got {type(include_goal).__name__}"
            )
        self._action_space_spec = action_space_spec
        self._include_goal = include_goal
        self._rng = np.random.default_rng(seed_val)

    @property
    def action_space_spec(self) -> ActionSpaceSpec:
        return self._action_space_spec

    def act(self, observation: AgentObservation) -> int:
        """Select a normalized discrete action token from pixel-only input."""
        if not isinstance(observation, AgentObservation):
            raise TypeError(
                f"RandomAgent requires AgentObservation, got {type(observation).__name__}"
            )
        assert_no_privileged_leakage(observation, include_goal=self._include_goal)
        model_input = observation.to_model_input(include_goal=self._include_goal)
        _ = model_input["rgb"]
        return int(self._rng.integers(0, self._action_space_spec.n))
