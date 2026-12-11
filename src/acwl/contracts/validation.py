"""Validation helpers for observations, actions, transition metadata, and leakage checks."""

from __future__ import annotations

import json
from dataclasses import fields
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema
from jsonschema import Draft202012Validator
import numpy as np

from acwl.contracts.types import ActionSpaceSpec, AgentObservation

SCHEMA_VERSION = "1.0.0"
PREPROCESSING_VERSION = "raw_rgb_uint8_v1"

ALLOWED_OBSERVATION_FIELDS = frozenset(
    {
        "rgb",
        "env_id",
        "episode_id",
        "step_id",
        "goal",
        "proprioception",
        "channel_order",
    }
)

FORBIDDEN_PRIVILEGED_KEYS = frozenset(
    {
        "image",
        "direction",
        "state_vector",
        "object_annotations",
        "hidden_rule_id",
        "achievement_ids",
        "info",
        "diagnostics",
        "seed",
        "future_obs",
        "next_obs",
        "simulator_state",
    }
)

_DEFAULT_SCHEMA_PATH = (
    Path(__file__).resolve().parents[3] / "schemas" / "transition.schema.json"
)


def load_transition_schema(schema_path: Path | None = None) -> dict[str, Any]:
    """Load the JSON Schema for transition metadata."""
    path = schema_path or _DEFAULT_SCHEMA_PATH
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_rgb_observation(obs: AgentObservation) -> None:
    """Verify an AgentObservation satisfies the pixel-only RGB contract."""
    if not isinstance(obs, AgentObservation):
        raise TypeError(f"Expected AgentObservation, got {type(obs).__name__}")
    if obs.rgb.ndim != 3 or obs.rgb.shape[2] != 3 or obs.rgb.dtype != np.uint8:
        raise ValueError(
            f"Invalid RGB tensor: shape={obs.rgb.shape}, dtype={obs.rgb.dtype}"
        )
    if obs.channel_order != "RGB":
        raise ValueError(f"Expected RGB channel order, got {obs.channel_order}")
    if obs.proprioception is not None:
        raise ValueError("proprioception must be None in pixel-only mode")


def validate_action_token(action_token: int, spec: ActionSpaceSpec) -> int:
    """Validate an action token against an ActionSpaceSpec and return normalized int."""
    native = spec.to_native(action_token)
    return spec.to_token(native)


@lru_cache(maxsize=8)
def _cached_validator_for_json(schema_json: str) -> Draft202012Validator:
    schema = json.loads(schema_json)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def build_transition_validator(
    schema: dict[str, Any] | None = None,
) -> Draft202012Validator:
    """Return a cached Draft 2020-12 validator for transition metadata."""
    loaded_schema = schema or load_transition_schema()
    return _cached_validator_for_json(json.dumps(loaded_schema, sort_keys=True))


def validate_transition_metadata(
    metadata: dict[str, Any],
    schema: dict[str, Any] | None = None,
    *,
    validator: Draft202012Validator | None = None,
) -> None:
    """Validate serialized transition metadata against schemas/transition.schema.json."""
    active_validator = validator or build_transition_validator(schema)
    active_validator.validate(metadata)


def assert_no_privileged_leakage(
    observation: AgentObservation,
    include_goal: bool = False,
) -> None:
    """Audit AgentObservation and its extracted model input for disallowed fields."""
    validate_rgb_observation(observation)
    obs_field_names = {f.name for f in fields(observation)}
    if not obs_field_names.issubset(ALLOWED_OBSERVATION_FIELDS):
        extra = obs_field_names - ALLOWED_OBSERVATION_FIELDS
        raise AssertionError(f"Unexpected AgentObservation fields: {sorted(extra)}")
    extra_attrs = set(vars(observation).keys()) - ALLOWED_OBSERVATION_FIELDS
    if extra_attrs:
        raise AssertionError(
            f"Unexpected dynamic attributes on AgentObservation: {sorted(extra_attrs)}"
        )

    model_input = observation.to_model_input(include_goal=include_goal)
    expected_keys = {"rgb", "goal"} if include_goal else {"rgb"}
    if set(model_input.keys()) != expected_keys:
        raise AssertionError(
            f"Model input keys {set(model_input.keys())} != expected {expected_keys}"
        )
    leaked = set(model_input.keys()) & FORBIDDEN_PRIVILEGED_KEYS
    if leaked:
        raise AssertionError(f"Forbidden privileged keys in model input: {sorted(leaked)}")
