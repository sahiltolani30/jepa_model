"""Reproducible controlled counterfactual data collection and balanced dataset utilities."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from acwl.contracts.types import AgentObservation, PrivilegedDiagnostics
from acwl.data.storage import (
    EpisodeKey,
    EpisodeReplayStore,
    compute_frame_id,
)
from acwl.envs.minigrid_env import MiniGridPixelAdapter
from acwl.training.dataset import M2SequenceBatch

COUNTERFACTUAL_INDEX_VERSION = "1.0.0"

STATE_BUCKET_NAMES: tuple[str, ...] = (
    "facing_empty",
    "facing_wall_or_closed_door",
    "facing_key",
    "carrying_key_facing_empty",
    "carrying_key_facing_door",
    "open_door_goal_room",
    "facing_goal",
)

TRANSITION_CHANGE_TYPES: tuple[str, ...] = (
    "agent_moved",
    "agent_rotated",
    "key_picked_up",
    "key_dropped",
    "door_toggled",
    "goal_reached",
    "no_change",
)


def _validate_non_bool_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    ival = int(value)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}")
    return ival


def _validate_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _extract_raw_minigrid_symbolic_state(env: Any) -> dict[str, Any]:
    unwrapped = getattr(env, "unwrapped", env)
    grid = getattr(unwrapped, "grid", None)
    agent_pos_raw = getattr(unwrapped, "agent_pos", None)
    agent_dir_raw = getattr(unwrapped, "agent_dir", None)
    if grid is None or agent_pos_raw is None or agent_dir_raw is None:
        raise RuntimeError(
            "Environment does not expose MiniGrid grid/agent_pos/agent_dir attributes"
        )

    agent_pos = [int(agent_pos_raw[0]), int(agent_pos_raw[1])]
    agent_dir = int(agent_dir_raw)

    front_pos_raw = getattr(unwrapped, "front_pos", None)
    if front_pos_raw is not None:
        front_pos = [int(front_pos_raw[0]), int(front_pos_raw[1])]
    else:
        dir_vec = unwrapped.dir_vec
        front_pos = [agent_pos[0] + int(dir_vec[0]), agent_pos[1] + int(dir_vec[1])]

    carrying_obj = getattr(unwrapped, "carrying", None)
    carrying = (
        {
            "type": str(carrying_obj.type),
            "color": str(carrying_obj.color),
        }
        if carrying_obj is not None
        else None
    )

    front_obj = None
    if 0 <= front_pos[0] < grid.width and 0 <= front_pos[1] < grid.height:
        front_obj = grid.get(front_pos[0], front_pos[1])
    front_cell = (
        {
            "type": str(front_obj.type),
            "color": str(front_obj.color),
            "is_open": bool(front_obj.is_open) if hasattr(front_obj, "is_open") else None,
            "is_locked": bool(front_obj.is_locked) if hasattr(front_obj, "is_locked") else None,
            "can_overlap": bool(front_obj.can_overlap()),
        }
        if front_obj is not None
        else None
    )

    grid_objects: list[dict[str, Any]] = []
    door_pos: list[int] | None = None
    door_is_open: bool | None = None
    door_is_locked: bool | None = None
    key_pos: list[int] | None = None
    goal_pos: list[int] | None = None

    for x in range(int(grid.width)):
        for y in range(int(grid.height)):
            cell = grid.get(x, y)
            if cell is None:
                continue
            ctype = str(cell.type)
            entry: dict[str, Any] = {
                "pos": [x, y],
                "type": ctype,
                "color": str(cell.color),
            }
            if hasattr(cell, "is_open"):
                entry["is_open"] = bool(cell.is_open)
            if hasattr(cell, "is_locked"):
                entry["is_locked"] = bool(cell.is_locked)
            grid_objects.append(entry)
            if ctype == "door":
                door_pos = [x, y]
                door_is_open = bool(getattr(cell, "is_open", False))
                door_is_locked = bool(getattr(cell, "is_locked", False))
            elif ctype == "key":
                key_pos = [x, y]
            elif ctype == "goal":
                goal_pos = [x, y]

    return {
        "grid_size": [int(grid.width), int(grid.height)],
        "agent_pos": agent_pos,
        "agent_dir": agent_dir,
        "front_pos": front_pos,
        "front_cell": front_cell,
        "carrying": carrying,
        "door_pos": door_pos,
        "door_is_open": door_is_open,
        "door_is_locked": door_is_locked,
        "key_pos": key_pos,
        "goal_pos": goal_pos,
        "grid_objects": grid_objects,
        "step_count": int(getattr(unwrapped, "step_count", 0)),
    }


def extract_minigrid_symbolic_state(adapter: MiniGridPixelAdapter) -> dict[str, Any]:
    """Extract diagnostic-only symbolic grid state from a MiniGridPixelAdapter.

    Intended strictly for dataset auditing, equivalence verification, and
    balanced state coverage analysis—never for agent or world-model inputs.
    """
    return _extract_raw_minigrid_symbolic_state(adapter._env)


def compute_diagnostic_hash(
    symbolic_state: dict[str, Any],
    diagnostics: PrivilegedDiagnostics | None,
) -> str:
    """Compute a deterministic SHA-256 hash over diagnostic simulator state."""
    diag_payload: dict[str, Any] = {"symbolic_state": symbolic_state}
    if diagnostics is not None:
        diag_payload["state_vector"] = (
            diagnostics.state_vector.tolist()
            if diagnostics.state_vector is not None
            else None
        )
        diag_payload["object_annotations"] = diagnostics.object_annotations
        diag_payload["hidden_rule_id"] = diagnostics.hidden_rule_id
        diag_payload["achievement_ids"] = diagnostics.achievement_ids
    encoded = json.dumps(diag_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def classify_minigrid_state_bucket(symbolic_state: dict[str, Any]) -> str:
    """Categorize a MiniGrid DoorKey symbolic state into a diagnostic state bucket."""
    agent_pos = symbolic_state["agent_pos"]
    front_cell = symbolic_state.get("front_cell")
    front_type = front_cell["type"] if front_cell is not None else "empty"
    front_is_open = bool(front_cell.get("is_open", False)) if front_cell is not None else False
    carrying = symbolic_state.get("carrying")
    carrying_type = carrying["type"] if carrying is not None else None
    door_pos = symbolic_state.get("door_pos")
    door_is_open = bool(symbolic_state.get("door_is_open", False))

    if front_type == "goal":
        return "facing_goal"
    if front_type == "key":
        return "facing_key"
    if carrying_type == "key" and front_type == "door":
        return "carrying_key_facing_door"
    if door_is_open and door_pos is not None and agent_pos[0] >= int(door_pos[0]):
        return "open_door_goal_room"
    if front_type == "wall" or (front_type == "door" and not front_is_open):
        return "facing_wall_or_closed_door"
    if carrying_type == "key":
        return "carrying_key_facing_empty"
    return "facing_empty"


def classify_minigrid_transition_change(
    pre_state: dict[str, Any],
    post_state: dict[str, Any],
    *,
    terminated: bool = False,
) -> str:
    """Classify the semantic state transition between two consecutive symbolic snapshots."""
    pre_goal = pre_state.get("goal_pos")
    if terminated and pre_goal is not None and post_state["agent_pos"] == pre_goal:
        return "goal_reached"
    if pre_state["agent_pos"] != post_state["agent_pos"]:
        return "agent_moved"
    if pre_state["agent_dir"] != post_state["agent_dir"]:
        return "agent_rotated"
    pre_carry = pre_state.get("carrying")
    post_carry = post_state.get("carrying")
    if pre_carry is None and post_carry is not None:
        return "key_picked_up"
    if pre_carry is not None and post_carry is None:
        return "key_dropped"
    if pre_state.get("door_is_open") != post_state.get("door_is_open"):
        return "door_toggled"
    return "no_change"


def compute_frame_diff_metrics(
    obs_rgb: np.ndarray,
    next_obs_rgb: np.ndarray,
) -> tuple[bool, float, float]:
    """Return ``(frame_changed, pixel_mse, changed_pixel_fraction)`` for two uint8 RGB frames."""
    if obs_rgb.shape != next_obs_rgb.shape:
        raise ValueError(
            f"obs_rgb shape {obs_rgb.shape} does not match next_obs_rgb shape {next_obs_rgb.shape}"
        )
    diff = obs_rgb.astype(np.float32) - next_obs_rgb.astype(np.float32)
    mse = float(np.mean(diff * diff))
    changed_mask = np.any(obs_rgb != next_obs_rgb, axis=-1)
    changed_frac = float(np.mean(changed_mask))
    frame_changed = not np.array_equal(obs_rgb, next_obs_rgb)
    return frame_changed, mse, changed_frac


@dataclass(frozen=True)
class StartingStateSpec:
    """Deterministic specification of a counterfactual starting state ``s_0``."""

    starting_state_id: str
    env_id: str
    seed: int
    prefix_actions: tuple[int, ...]
    state_bucket: str
    s0_obs_frame_id: str
    s0_diag_hash: str
    s0_diag_snapshot: dict[str, Any]
    context_frame_ids: tuple[str, ...]
    context_actions: tuple[int, ...]

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.starting_state_id, "starting_state_id")
        _validate_non_empty_str(self.env_id, "env_id")
        object.__setattr__(self, "seed", _validate_non_bool_int(self.seed, "seed", minimum=0))
        prefix = tuple(_validate_non_bool_int(a, "prefix_actions[]", minimum=0) for a in self.prefix_actions)
        object.__setattr__(self, "prefix_actions", prefix)
        _validate_non_empty_str(self.state_bucket, "state_bucket")
        _validate_non_empty_str(self.s0_obs_frame_id, "s0_obs_frame_id")
        _validate_non_empty_str(self.s0_diag_hash, "s0_diag_hash")
        object.__setattr__(self, "context_frame_ids", tuple(str(f) for f in self.context_frame_ids))
        ctx_acts = tuple(_validate_non_bool_int(a, "context_actions[]", minimum=0) for a in self.context_actions)
        object.__setattr__(self, "context_actions", ctx_acts)


@dataclass(frozen=True)
class CounterfactualSample:
    """One counterfactual branch from ``starting_state_id`` executing ``action`` at ``s_0``."""

    starting_state_id: str
    split: Literal["train", "val", "test"]
    env_id: str
    run_id: str
    episode_id: int
    anchor_step_id: int
    seed: int
    prefix_actions: tuple[int, ...]
    action: int
    action_name: str
    continuation_actions: tuple[int, ...]
    context_length: int
    horizon: int
    context_frame_ids: tuple[str, ...]
    context_actions: tuple[int, ...]
    s0_obs_frame_id: str
    next_obs_frame_id: str
    rollout_next_frame_ids: tuple[str, ...]
    reward: float
    terminated: bool
    truncated: bool
    frame_changed: bool
    pixel_mse: float
    changed_pixel_fraction: float
    state_bucket: str
    s0_diag_hash: str
    distinguishable_from_other_actions: bool
    unique_outcome_within_group: bool
    outcome_group_size: int

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.starting_state_id, "starting_state_id")
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got {self.split!r}")
        _validate_non_empty_str(self.env_id, "env_id")
        _validate_non_empty_str(self.run_id, "run_id")
        object.__setattr__(
            self, "episode_id", _validate_non_bool_int(self.episode_id, "episode_id", minimum=0)
        )
        object.__setattr__(
            self,
            "anchor_step_id",
            _validate_non_bool_int(self.anchor_step_id, "anchor_step_id", minimum=0),
        )
        object.__setattr__(self, "seed", _validate_non_bool_int(self.seed, "seed", minimum=0))
        object.__setattr__(
            self,
            "prefix_actions",
            tuple(_validate_non_bool_int(a, "prefix_actions[]", minimum=0) for a in self.prefix_actions),
        )
        object.__setattr__(self, "action", _validate_non_bool_int(self.action, "action", minimum=0))
        _validate_non_empty_str(self.action_name, "action_name")
        object.__setattr__(
            self,
            "continuation_actions",
            tuple(
                _validate_non_bool_int(a, "continuation_actions[]", minimum=0)
                for a in self.continuation_actions
            ),
        )
        object.__setattr__(
            self,
            "context_length",
            _validate_non_bool_int(self.context_length, "context_length", minimum=1),
        )
        object.__setattr__(
            self, "horizon", _validate_non_bool_int(self.horizon, "horizon", minimum=1)
        )
        object.__setattr__(self, "context_frame_ids", tuple(str(f) for f in self.context_frame_ids))
        object.__setattr__(
            self,
            "context_actions",
            tuple(_validate_non_bool_int(a, "context_actions[]", minimum=0) for a in self.context_actions),
        )
        _validate_non_empty_str(self.s0_obs_frame_id, "s0_obs_frame_id")
        _validate_non_empty_str(self.next_obs_frame_id, "next_obs_frame_id")
        object.__setattr__(
            self, "rollout_next_frame_ids", tuple(str(f) for f in self.rollout_next_frame_ids)
        )
        object.__setattr__(self, "reward", float(self.reward))
        object.__setattr__(self, "pixel_mse", float(self.pixel_mse))
        object.__setattr__(self, "changed_pixel_fraction", float(self.changed_pixel_fraction))
        _validate_non_empty_str(self.state_bucket, "state_bucket")
        _validate_non_empty_str(self.s0_diag_hash, "s0_diag_hash")
        object.__setattr__(
            self,
            "outcome_group_size",
            _validate_non_bool_int(self.outcome_group_size, "outcome_group_size", minimum=1),
        )

    @property
    def episode_key(self) -> EpisodeKey:
        return (self.env_id, self.run_id, self.episode_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "starting_state_id": self.starting_state_id,
            "split": self.split,
            "env_id": self.env_id,
            "run_id": self.run_id,
            "episode_id": self.episode_id,
            "episode_key": [self.env_id, self.run_id, self.episode_id],
            "anchor_step_id": self.anchor_step_id,
            "seed": self.seed,
            "prefix_actions": list(self.prefix_actions),
            "action": self.action,
            "action_name": self.action_name,
            "continuation_actions": list(self.continuation_actions),
            "context_length": self.context_length,
            "horizon": self.horizon,
            "context_frame_ids": list(self.context_frame_ids),
            "context_actions": list(self.context_actions),
            "s0_obs_frame_id": self.s0_obs_frame_id,
            "next_obs_frame_id": self.next_obs_frame_id,
            "rollout_next_frame_ids": list(self.rollout_next_frame_ids),
            "reward": self.reward,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "frame_changed": self.frame_changed,
            "pixel_mse": self.pixel_mse,
            "changed_pixel_fraction": self.changed_pixel_fraction,
            "state_bucket": self.state_bucket,
            "s0_diag_hash": self.s0_diag_hash,
            "distinguishable_from_other_actions": self.distinguishable_from_other_actions,
            "unique_outcome_within_group": self.unique_outcome_within_group,
            "outcome_group_size": self.outcome_group_size,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CounterfactualSample:
        return cls(
            starting_state_id=str(payload["starting_state_id"]),
            split=payload["split"],
            env_id=str(payload["env_id"]),
            run_id=str(payload["run_id"]),
            episode_id=int(payload["episode_id"]),
            anchor_step_id=int(payload["anchor_step_id"]),
            seed=int(payload["seed"]),
            prefix_actions=tuple(int(a) for a in payload["prefix_actions"]),
            action=int(payload["action"]),
            action_name=str(payload["action_name"]),
            continuation_actions=tuple(int(a) for a in payload["continuation_actions"]),
            context_length=int(payload["context_length"]),
            horizon=int(payload["horizon"]),
            context_frame_ids=tuple(str(f) for f in payload["context_frame_ids"]),
            context_actions=tuple(int(a) for a in payload["context_actions"]),
            s0_obs_frame_id=str(payload["s0_obs_frame_id"]),
            next_obs_frame_id=str(payload["next_obs_frame_id"]),
            rollout_next_frame_ids=tuple(str(f) for f in payload["rollout_next_frame_ids"]),
            reward=float(payload["reward"]),
            terminated=bool(payload["terminated"]),
            truncated=bool(payload["truncated"]),
            frame_changed=bool(payload["frame_changed"]),
            pixel_mse=float(payload["pixel_mse"]),
            changed_pixel_fraction=float(payload["changed_pixel_fraction"]),
            state_bucket=str(payload["state_bucket"]),
            s0_diag_hash=str(payload["s0_diag_hash"]),
            distinguishable_from_other_actions=bool(payload["distinguishable_from_other_actions"]),
            unique_outcome_within_group=bool(payload["unique_outcome_within_group"]),
            outcome_group_size=int(payload["outcome_group_size"]),
        )


@dataclass(frozen=True)
class CounterfactualStateGroup:
    """Complete set of counterfactual action branches originating from one ``s_0``."""

    starting_state_id: str
    split: Literal["train", "val", "test"]
    env_id: str
    seed: int
    prefix_actions: tuple[int, ...]
    anchor_step_id: int
    state_bucket: str
    s0_obs_frame_id: str
    s0_diag_hash: str
    s0_diag_snapshot: dict[str, Any]
    context_frame_ids: tuple[str, ...]
    context_actions: tuple[int, ...]
    samples: tuple[CounterfactualSample, ...]
    num_distinct_next_frames: int
    num_changed_actions: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "starting_state_id": self.starting_state_id,
            "split": self.split,
            "env_id": self.env_id,
            "seed": self.seed,
            "prefix_actions": list(self.prefix_actions),
            "anchor_step_id": self.anchor_step_id,
            "state_bucket": self.state_bucket,
            "s0_obs_frame_id": self.s0_obs_frame_id,
            "s0_diag_hash": self.s0_diag_hash,
            "s0_diag_snapshot": self.s0_diag_snapshot,
            "context_frame_ids": list(self.context_frame_ids),
            "context_actions": list(self.context_actions),
            "num_distinct_next_frames": self.num_distinct_next_frames,
            "num_changed_actions": self.num_changed_actions,
            "samples": [s.to_dict() for s in self.samples],
        }


@dataclass(frozen=True)
class CounterfactualCollectionResult:
    """Outputs and metadata produced by ``collect_minigrid_counterfactual_dataset``."""

    output_dir: Path
    replay_dir: Path
    index_path: Path
    stats_path: Path
    env_id: str
    run_id: str
    seed: int
    context_length: int
    horizon: int
    num_starting_states: int
    num_train_states: int
    num_val_states: int
    num_branches: int
    groups: tuple[CounterfactualStateGroup, ...]
    train_starting_state_ids: tuple[str, ...]
    val_starting_state_ids: tuple[str, ...]
    train_episode_keys: tuple[EpisodeKey, ...]
    val_episode_keys: tuple[EpisodeKey, ...]
    stats: dict[str, Any]


def verify_starting_state_equivalence(
    *,
    starting_state_id: str,
    action: int,
    expected_rgb: np.ndarray,
    actual_rgb: np.ndarray,
    expected_diag_hash: str,
    actual_diag_hash: str,
    expected_frame_id: str | None = None,
) -> None:
    """Verify byte-identical pixel and diagnostic equivalence before stepping ``action``.

    Raises ``RuntimeError`` on any pixel or simulator-state mismatch so counterfactual
    branches are guaranteed to originate from the exact same ``s_0``.
    """
    actual_frame_id = compute_frame_id(actual_rgb)
    exp_frame_id = expected_frame_id or compute_frame_id(expected_rgb)

    if expected_rgb.shape != actual_rgb.shape or not np.array_equal(expected_rgb, actual_rgb):
        raise RuntimeError(
            f"Starting-state equivalence check failed for {starting_state_id!r} action={action}: "
            f"obs_rgb pixel mismatch (expected frame_id={exp_frame_id}, actual frame_id={actual_frame_id})"
        )
    if actual_frame_id != exp_frame_id:
        raise RuntimeError(
            f"Starting-state equivalence check failed for {starting_state_id!r} action={action}: "
            f"frame_id mismatch (expected={exp_frame_id}, actual={actual_frame_id})"
        )
    if actual_diag_hash != expected_diag_hash:
        raise RuntimeError(
            f"Starting-state equivalence check failed for {starting_state_id!r} action={action}: "
            f"diagnostic state hash mismatch (expected={expected_diag_hash}, actual={actual_diag_hash})"
        )


@dataclass(frozen=True)
class _ReplayedPrefix:
    obs_s0: AgentObservation
    diag_s0: PrivilegedDiagnostics | None
    symbolic_s0: dict[str, Any]
    diag_hash_s0: str
    prefix_transitions: tuple[dict[str, Any], ...]
    context_frame_ids: tuple[str, ...]
    context_actions: tuple[int, ...]


def replay_to_starting_state(
    adapter: MiniGridPixelAdapter,
    *,
    seed: int,
    episode_id: int,
    prefix_actions: Sequence[int],
    context_length: int = 4,
) -> _ReplayedPrefix:
    """Reset ``adapter`` to ``seed`` and replay ``prefix_actions`` up to ``s_0``."""
    k = _validate_non_bool_int(context_length, "context_length", minimum=1)
    if not adapter.collect_diagnostics:
        raise ValueError(
            "Adapter must have collect_diagnostics=True during counterfactual verification"
        )

    reset_res = adapter.reset(seed=seed, episode_id=episode_id)
    obs = reset_res.observation
    diag = reset_res.diagnostics

    frame_history: list[str] = [compute_frame_id(obs.rgb)]
    action_history: list[int] = []
    prefix_transitions: list[dict[str, Any]] = []

    for step_idx, raw_action in enumerate(prefix_actions):
        action_token = _validate_non_bool_int(raw_action, "prefix_actions[]", minimum=0)
        native_action = adapter.action_space_spec.to_native(action_token)
        step_res = adapter.step(action_token)
        if step_res.episode_ended:
            raise RuntimeError(
                f"Prefix ended prematurely at step {step_idx} for seed={seed} "
                f"(terminated={step_res.terminated}, truncated={step_res.truncated})"
            )
        prefix_transitions.append(
            {
                "step_id": obs.step_id,
                "obs_rgb": obs.rgb,
                "next_obs_rgb": step_res.observation.rgb,
                "action_native": native_action,
                "action_token": action_token,
                "action_repeat": int(getattr(step_res, "action_repeat", adapter.action_repeat)),
                "reward": float(step_res.reward),
                "terminated": bool(step_res.terminated),
                "truncated": bool(step_res.truncated),
                "goal": obs.goal,
            }
        )
        obs = step_res.observation
        diag = step_res.diagnostics
        frame_history.append(compute_frame_id(obs.rgb))
        action_history.append(action_token)

    symbolic_s0 = extract_minigrid_symbolic_state(adapter)
    diag_hash_s0 = compute_diagnostic_hash(symbolic_s0, diag)
    ctx_frames = tuple(frame_history[-k:])
    ctx_acts = tuple(action_history[-(k - 1) :]) if k > 1 else ()

    return _ReplayedPrefix(
        obs_s0=obs,
        diag_s0=diag,
        symbolic_s0=symbolic_s0,
        diag_hash_s0=diag_hash_s0,
        prefix_transitions=tuple(prefix_transitions),
        context_frame_ids=ctx_frames,
        context_actions=ctx_acts,
    )


def _discover_candidates_for_seed(
    adapter: MiniGridPixelAdapter,
    *,
    seed: int,
    min_prefix_length: int,
    max_bfs_expansions: int = 350,
) -> dict[str, tuple[int, ...]]:
    """Use real simulator transitions (BFS over symbolic state keys) to find shortest
    prefixes reaching diverse state buckets for ``seed`` with ``len(prefix) >= min_prefix_length``.

    Steps ``adapter._env`` directly during graph search to avoid redundant RGB rendering,
    then callers replay selected prefixes through the full pixel adapter for verification.
    """
    raw_env = adapter._env
    action_spec = adapter.action_space_spec
    n_actions = action_spec.n
    # Prioritize turn/forward/pickup/drop/toggle over `done` (token 6).
    explore_actions = [a for a in range(n_actions) if a != 6]

    def _replay_raw(prefix: Sequence[int]) -> dict[str, Any]:
        raw_env.reset(seed=seed)
        for act_tok in prefix:
            raw_env.step(action_spec.to_native(act_tok))
        return _extract_raw_minigrid_symbolic_state(raw_env)

    s0_sym = _replay_raw(())
    start_key = (
        tuple(s0_sym["agent_pos"]),
        int(s0_sym["agent_dir"]),
        s0_sym["carrying"]["type"] if s0_sym["carrying"] else None,
        bool(s0_sym["door_is_open"]),
        tuple(s0_sym["key_pos"]) if s0_sym["key_pos"] else None,
    )

    visited: set[tuple[Any, ...]] = {(*start_key, 0)}
    visited_states: set[tuple[Any, ...]] = {start_key}
    queue: deque[tuple[int, ...]] = deque([()])
    found: dict[str, tuple[int, ...]] = {}
    expansions = 0

    while queue and expansions < max_bfs_expansions and len(found) < len(STATE_BUCKET_NAMES):
        prefix = queue.popleft()
        expansions += 1
        sym_cur = _replay_raw(prefix)
        bucket = classify_minigrid_state_bucket(sym_cur)
        if len(prefix) >= min_prefix_length and bucket not in found:
            found[bucket] = prefix

        if len(prefix) >= 16:
            continue

        for act in explore_actions:
            if act != explore_actions[0]:
                _replay_raw(prefix)
            _, _, terminated, truncated, _ = raw_env.step(action_spec.to_native(act))
            if terminated or truncated:
                continue
            sym = _extract_raw_minigrid_symbolic_state(raw_env)
            state_key = (
                tuple(sym["agent_pos"]),
                int(sym["agent_dir"]),
                sym["carrying"]["type"] if sym["carrying"] else None,
                bool(sym["door_is_open"]),
                tuple(sym["key_pos"]) if sym["key_pos"] else None,
            )
            new_prefix = prefix + (act,)
            if len(new_prefix) <= min_prefix_length:
                depth_key = (*state_key, len(new_prefix))
                if depth_key not in visited:
                    visited.add(depth_key)
                    queue.append(new_prefix)
            elif state_key not in visited_states:
                visited_states.add(state_key)
                queue.append(new_prefix)

    return found


def discover_minigrid_starting_states(
    *,
    env_id: str = "MiniGrid-DoorKey-5x5-v0",
    num_states: int = 100,
    base_seed: int = 1000,
    max_steps: int = 100,
    context_length: int = 4,
    min_prefix_length: int | None = None,
    seed: int = 42,
    bucket_targets: dict[str, int] | None = None,
    adapter_factory: Callable[[], MiniGridPixelAdapter] | None = None,
) -> tuple[StartingStateSpec, ...]:
    """Discover balanced, reproducible starting states across seeded MiniGrid episodes."""
    n_target = _validate_non_bool_int(num_states, "num_states", minimum=1)
    resolved_base_seed = _validate_non_bool_int(base_seed, "base_seed", minimum=0)
    k = _validate_non_bool_int(context_length, "context_length", minimum=1)
    min_pref = (
        k - 1
        if min_prefix_length is None
        else _validate_non_bool_int(min_prefix_length, "min_prefix_length", minimum=0)
    )
    resolved_seed = _validate_non_bool_int(seed, "seed", minimum=0)

    if bucket_targets is None:
        base_quota, remainder = divmod(n_target, len(STATE_BUCKET_NAMES))
        targets = {
            name: base_quota + (1 if idx < remainder else 0)
            for idx, name in enumerate(STATE_BUCKET_NAMES)
        }
    else:
        targets = {str(key): int(val) for key, val in bucket_targets.items()}

    adapter = (
        adapter_factory()
        if adapter_factory is not None
        else MiniGridPixelAdapter(
            env_id=env_id,
            max_steps=max_steps,
            include_goal=False,
            collect_diagnostics=True,
        )
    )

    rng = np.random.default_rng(resolved_seed)
    bucket_pools: dict[str, list[tuple[int, tuple[int, ...]]]] = {
        name: [] for name in targets
    }
    used_seeds: set[int] = set()
    selected_specs: list[StartingStateSpec] = []

    try:
        # First pass: collect 1 state per distinct seed so train/val splits have disjoint layouts.
        max_seed_scan = max(n_target * 3, n_target + 80)
        candidate_seeds = [resolved_base_seed + i for i in range(max_seed_scan)]
        # Cycle target bucket priority fairly across seeds so every bucket fills evenly.
        bucket_order = list(targets.keys())

        for seed_idx, ep_seed in enumerate(candidate_seeds):
            if all(len(bucket_pools[b]) >= targets[b] for b in bucket_order):
                break
            found = _discover_candidates_for_seed(
                adapter,
                seed=ep_seed,
                min_prefix_length=min_pref,
            )
            # Pick the most under-filled bucket available for this seed (tie-break rotated).
            rotated = bucket_order[seed_idx % len(bucket_order) :] + bucket_order[: seed_idx % len(bucket_order)]
            unfilled = [
                b
                for b in rotated
                if b in found and len(bucket_pools[b]) < targets[b]
            ]
            if unfilled:
                chosen_bucket = min(
                    unfilled,
                    key=lambda b: (len(bucket_pools[b]) / max(targets[b], 1), rotated.index(b)),
                )
                bucket_pools[chosen_bucket].append((ep_seed, found[chosen_bucket]))
                used_seeds.add(ep_seed)

        # Fallback second pass if any bucket still needs entries (reusing unused buckets on scanned seeds).
        if sum(len(v) for v in bucket_pools.values()) < n_target:
            for ep_seed in candidate_seeds:
                if sum(len(v) for v in bucket_pools.values()) >= n_target:
                    break
                if ep_seed in used_seeds:
                    continue
                found = _discover_candidates_for_seed(
                    adapter,
                    seed=ep_seed,
                    min_prefix_length=min_pref,
                )
                for b, pref in found.items():
                    if b in bucket_pools and sum(len(v) for v in bucket_pools.values()) < n_target:
                        if len(bucket_pools[b]) < targets[b]:
                            bucket_pools[b].append((ep_seed, pref))
                            used_seeds.add(ep_seed)
                            break

        # Final deterministic ordering by bucket + seed.
        chosen_pairs: list[tuple[str, int, tuple[int, ...]]] = []
        for b in bucket_order:
            for ep_seed, pref in bucket_pools[b]:
                chosen_pairs.append((b, ep_seed, pref))

        # If total still below n_target (e.g., unusual custom bucket_targets), fill from remaining seeds.
        if len(chosen_pairs) < n_target:
            for ep_seed in candidate_seeds:
                if len(chosen_pairs) >= n_target:
                    break
                if ep_seed in used_seeds:
                    continue
                found = _discover_candidates_for_seed(
                    adapter, seed=ep_seed, min_prefix_length=min_pref
                )
                if found:
                    b = sorted(found.keys())[int(rng.integers(0, len(found)))]
                    chosen_pairs.append((b, ep_seed, found[b]))
                    used_seeds.add(ep_seed)

        chosen_pairs = chosen_pairs[:n_target]
        for idx, (bucket, ep_seed, prefix) in enumerate(chosen_pairs):
            replay = replay_to_starting_state(
                adapter,
                seed=ep_seed,
                episode_id=idx,
                prefix_actions=prefix,
                context_length=k,
            )
            s0_frame_id = compute_frame_id(replay.obs_s0.rgb)
            selected_specs.append(
                StartingStateSpec(
                    starting_state_id=f"cf_state_{idx:04d}",
                    env_id=env_id,
                    seed=ep_seed,
                    prefix_actions=prefix,
                    state_bucket=bucket,
                    s0_obs_frame_id=s0_frame_id,
                    s0_diag_hash=replay.diag_hash_s0,
                    s0_diag_snapshot=replay.symbolic_s0,
                    context_frame_ids=replay.context_frame_ids,
                    context_actions=replay.context_actions,
                )
            )
    finally:
        adapter.close()

    return tuple(selected_specs)


def train_val_starting_state_split(
    specs: Sequence[StartingStateSpec],
    *,
    val_fraction: float = 0.2,
    seed: int = 0,
    stratify_by_bucket: bool = True,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split ``StartingStateSpec`` IDs into strictly disjoint train and val tuples.

    Guarantees that all counterfactual branches sharing a ``starting_state_id``
    reside in the exact same split. When ``stratify_by_bucket=True``, preserves
    balanced bucket coverage across both train and validation splits.
    """
    if isinstance(val_fraction, (bool, np.bool_)) or not isinstance(
        val_fraction, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"val_fraction must be a float, got {type(val_fraction).__name__}")
    vf = float(val_fraction)
    if not np.isfinite(vf) or vf < 0.0 or vf > 1.0:
        raise ValueError(f"val_fraction must be in [0.0, 1.0], got {val_fraction!r}")
    resolved_seed = _validate_non_bool_int(seed, "seed", minimum=0)
    if not isinstance(stratify_by_bucket, bool):
        raise TypeError(
            f"stratify_by_bucket must be a bool, got {type(stratify_by_bucket).__name__}"
        )

    state_ids = [s.starting_state_id for s in specs]
    if len(state_ids) != len(set(state_ids)):
        raise ValueError("Duplicate starting_state_id encountered in specs")

    n = len(specs)
    if n == 0:
        return (), ()
    if vf == 0.0:
        return tuple(sorted(state_ids)), ()
    if vf == 1.0:
        return (), tuple(sorted(state_ids))

    rng = np.random.default_rng(resolved_seed)
    target_val_total = 0 if n == 1 else min(n - 1, max(1, int(round(n * vf))))

    if not stratify_by_bucket:
        perm = rng.permutation(n)
        val_ids = tuple(sorted(state_ids[int(i)] for i in perm[:target_val_total]))
        train_ids = tuple(sorted(state_ids[int(i)] for i in perm[target_val_total:]))
        return train_ids, val_ids

    by_bucket: dict[str, list[StartingStateSpec]] = {}
    for spec in specs:
        by_bucket.setdefault(spec.state_bucket, []).append(spec)

    # Largest-remainder allocation so stratified val counts sum exactly to target_val_total.
    sorted_buckets = sorted(by_bucket.keys())
    raw_alloc = {b: len(by_bucket[b]) * vf for b in sorted_buckets}
    val_counts = {
        b: min(len(by_bucket[b]) - 1, int(np.floor(raw_alloc[b]))) if len(by_bucket[b]) > 1 else 0
        for b in sorted_buckets
    }
    remaining = target_val_total - sum(val_counts.values())
    if remaining > 0:
        order = sorted(
            sorted_buckets,
            key=lambda b: (raw_alloc[b] - val_counts[b], len(by_bucket[b])),
            reverse=True,
        )
        for b in order:
            if remaining <= 0:
                break
            cap = len(by_bucket[b]) - 1 if len(by_bucket[b]) > 1 else 1
            if val_counts[b] < cap:
                val_counts[b] += 1
                remaining -= 1

    val_set: set[str] = set()
    train_set: set[str] = set()
    for b in sorted_buckets:
        items = sorted(by_bucket[b], key=lambda s: s.starting_state_id)
        perm = rng.permutation(len(items))
        k_val = val_counts[b]
        for pos, idx in enumerate(perm):
            sid = items[int(idx)].starting_state_id
            if pos < k_val:
                val_set.add(sid)
            else:
                train_set.add(sid)

    assert not (train_set & val_set)
    return tuple(sorted(train_set)), tuple(sorted(val_set))


def collect_minigrid_counterfactual_dataset(
    output_dir: str | Path,
    *,
    env_id: str = "MiniGrid-DoorKey-5x5-v0",
    run_id: str = "m2_counterfactual_v1",
    num_states: int = 100,
    val_fraction: float = 0.2,
    seed: int = 42,
    base_env_seed: int = 1000,
    max_steps: int = 100,
    context_length: int = 4,
    horizon: int = 4,
    continuation_actions: Sequence[int] | None = None,
    specs: Sequence[StartingStateSpec] | None = None,
    stats_path: str | Path | None = None,
    adapter_factory: Callable[[], MiniGridPixelAdapter] | None = None,
) -> CounterfactualCollectionResult:
    """Collect a reproducible, balanced counterfactual dataset into ``EpisodeReplayStore``."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    replay_dir = out_path / "replay"
    index_path = out_path / "counterfactual_index.json"
    resolved_stats_path = Path(stats_path) if stats_path is not None else out_path / "dataset_stats.json"

    k = _validate_non_bool_int(context_length, "context_length", minimum=1)
    h = _validate_non_bool_int(horizon, "horizon", minimum=1)
    resolved_seed = _validate_non_bool_int(seed, "seed", minimum=0)
    _validate_non_empty_str(env_id, "env_id")
    _validate_non_empty_str(run_id, "run_id")

    if continuation_actions is None:
        default_suffix = [2, 0, 2]
        cont_acts = tuple(default_suffix[i % len(default_suffix)] for i in range(max(h - 1, 0)))
    else:
        cont_acts = tuple(
            _validate_non_bool_int(a, "continuation_actions[]", minimum=0)
            for a in continuation_actions
        )
        if len(cont_acts) != h - 1:
            raise ValueError(
                f"continuation_actions must have length horizon - 1 ({h - 1}), got {len(cont_acts)}"
            )

    resolved_specs = (
        tuple(specs)
        if specs is not None
        else discover_minigrid_starting_states(
            env_id=env_id,
            num_states=num_states,
            base_seed=base_env_seed,
            max_steps=max_steps,
            context_length=k,
            seed=resolved_seed,
            adapter_factory=adapter_factory,
        )
    )
    if not resolved_specs:
        raise ValueError("No starting states available for counterfactual collection")

    train_ids, val_ids = train_val_starting_state_split(
        resolved_specs,
        val_fraction=val_fraction,
        seed=resolved_seed,
        stratify_by_bucket=True,
    )
    train_id_set = set(train_ids)
    val_id_set = set(val_ids)
    if train_id_set & val_id_set:
        raise RuntimeError("Train and val starting_state_id sets overlap")

    adapter = (
        adapter_factory()
        if adapter_factory is not None
        else MiniGridPixelAdapter(
            env_id=env_id,
            max_steps=max_steps,
            include_goal=False,
            collect_diagnostics=True,
        )
    )
    action_spec = adapter.action_space_spec
    n_actions = action_spec.n
    store = EpisodeReplayStore(replay_dir, storage_format="packed_zlib")

    groups: list[CounterfactualStateGroup] = []
    all_samples: list[CounterfactualSample] = []
    train_episode_keys: list[EpisodeKey] = []
    val_episode_keys: list[EpisodeKey] = []
    next_episode_id = 0

    try:
        for spec in resolved_specs:
            split: Literal["train", "val"] = (
                "val" if spec.starting_state_id in val_id_set else "train"
            )
            # Reference replay from seed to capture expected s_0 RGB and diagnostics.
            ref_replay = replay_to_starting_state(
                adapter,
                seed=spec.seed,
                episode_id=next_episode_id,
                prefix_actions=spec.prefix_actions,
                context_length=k,
            )
            expected_s0_rgb = np.array(ref_replay.obs_s0.rgb, copy=True)
            expected_s0_frame_id = compute_frame_id(expected_s0_rgb)
            expected_s0_diag_hash = ref_replay.diag_hash_s0
            if expected_s0_frame_id != spec.s0_obs_frame_id:
                raise RuntimeError(
                    f"Reference replay mismatch for {spec.starting_state_id}: "
                    f"expected s0_obs_frame_id={spec.s0_obs_frame_id}, got {expected_s0_frame_id}"
                )
            if expected_s0_diag_hash != spec.s0_diag_hash:
                raise RuntimeError(
                    f"Reference replay diagnostic mismatch for {spec.starting_state_id}"
                )

            raw_branch_outcomes: list[dict[str, Any]] = []
            for action_token in range(n_actions):
                ep_id = next_episode_id
                next_episode_id += 1

                # Reset independently & replay prefix from scratch for every counterfactual action.
                branch_replay = replay_to_starting_state(
                    adapter,
                    seed=spec.seed,
                    episode_id=ep_id,
                    prefix_actions=spec.prefix_actions,
                    context_length=k,
                )
                verify_starting_state_equivalence(
                    starting_state_id=spec.starting_state_id,
                    action=action_token,
                    expected_rgb=expected_s0_rgb,
                    actual_rgb=branch_replay.obs_s0.rgb,
                    expected_diag_hash=expected_s0_diag_hash,
                    actual_diag_hash=branch_replay.diag_hash_s0,
                    expected_frame_id=expected_s0_frame_id,
                )

                # Store prefix transitions [0 .. P-1] in EpisodeReplayStore.
                for p_tr in branch_replay.prefix_transitions:
                    store.add_transition(
                        env_id=env_id,
                        run_id=run_id,
                        episode_id=ep_id,
                        step_id=p_tr["step_id"],
                        seed=spec.seed,
                        obs_rgb=p_tr["obs_rgb"],
                        next_obs_rgb=p_tr["next_obs_rgb"],
                        action_native=p_tr["action_native"],
                        action_token=p_tr["action_token"],
                        action_repeat=p_tr["action_repeat"],
                        reward=p_tr["reward"],
                        terminated=p_tr["terminated"],
                        truncated=p_tr["truncated"],
                        goal=p_tr["goal"],
                    )

                # Execute counterfactual action a at s_0, followed by continuation_actions up to horizon H.
                rollout_actions = (action_token,) + cont_acts
                cur_obs = branch_replay.obs_s0
                anchor_step_id = cur_obs.step_id
                first_step_res = None
                rollout_next_fids: list[str] = []

                for r_idx, r_act in enumerate(rollout_actions):
                    native_r_act = action_spec.to_native(r_act)
                    step_res = adapter.step(r_act)
                    if r_idx == 0:
                        first_step_res = step_res
                    next_fid = compute_frame_id(step_res.observation.rgb)
                    rollout_next_fids.append(next_fid)
                    store.add_transition(
                        env_id=env_id,
                        run_id=run_id,
                        episode_id=ep_id,
                        step_id=cur_obs.step_id,
                        seed=spec.seed,
                        obs_rgb=cur_obs.rgb,
                        next_obs_rgb=step_res.observation.rgb,
                        action_native=native_r_act,
                        action_token=r_act,
                        action_repeat=int(getattr(step_res, "action_repeat", adapter.action_repeat)),
                        reward=float(step_res.reward),
                        terminated=bool(step_res.terminated),
                        truncated=bool(step_res.truncated),
                        goal=cur_obs.goal,
                    )
                    cur_obs = step_res.observation
                    if step_res.episode_ended:
                        break

                assert first_step_res is not None
                frame_changed, mse, changed_frac = compute_frame_diff_metrics(
                    expected_s0_rgb, first_step_res.observation.rgb
                )
                ep_key: EpisodeKey = (env_id, run_id, ep_id)
                if split == "train":
                    train_episode_keys.append(ep_key)
                else:
                    val_episode_keys.append(ep_key)

                raw_branch_outcomes.append(
                    {
                        "episode_id": ep_id,
                        "anchor_step_id": anchor_step_id,
                        "action": action_token,
                        "action_name": action_spec.action_name(action_token),
                        "next_obs_frame_id": rollout_next_fids[0],
                        "rollout_next_frame_ids": tuple(rollout_next_fids),
                        "reward": float(first_step_res.reward),
                        "terminated": bool(first_step_res.terminated),
                        "truncated": bool(first_step_res.truncated),
                        "frame_changed": frame_changed,
                        "pixel_mse": mse,
                        "changed_pixel_fraction": changed_frac,
                    }
                )

            # Determine distinguishability across the n_actions counterfactual branches of s_0.
            outcome_counts = Counter(b["next_obs_frame_id"] for b in raw_branch_outcomes)
            distinct_next_frames = len(outcome_counts)
            group_samples: list[CounterfactualSample] = []

            for b in raw_branch_outcomes:
                count_same = outcome_counts[b["next_obs_frame_id"]]
                distinguishable = distinct_next_frames > 1
                unique_outcome = count_same == 1
                sample = CounterfactualSample(
                    starting_state_id=spec.starting_state_id,
                    split=split,
                    env_id=env_id,
                    run_id=run_id,
                    episode_id=int(b["episode_id"]),
                    anchor_step_id=int(b["anchor_step_id"]),
                    seed=spec.seed,
                    prefix_actions=spec.prefix_actions,
                    action=int(b["action"]),
                    action_name=str(b["action_name"]),
                    continuation_actions=cont_acts,
                    context_length=k,
                    horizon=h,
                    context_frame_ids=ref_replay.context_frame_ids,
                    context_actions=ref_replay.context_actions,
                    s0_obs_frame_id=expected_s0_frame_id,
                    next_obs_frame_id=str(b["next_obs_frame_id"]),
                    rollout_next_frame_ids=tuple(b["rollout_next_frame_ids"]),
                    reward=float(b["reward"]),
                    terminated=bool(b["terminated"]),
                    truncated=bool(b["truncated"]),
                    frame_changed=bool(b["frame_changed"]),
                    pixel_mse=float(b["pixel_mse"]),
                    changed_pixel_fraction=float(b["changed_pixel_fraction"]),
                    state_bucket=spec.state_bucket,
                    s0_diag_hash=expected_s0_diag_hash,
                    distinguishable_from_other_actions=distinguishable,
                    unique_outcome_within_group=unique_outcome,
                    outcome_group_size=count_same,
                )
                group_samples.append(sample)
                all_samples.append(sample)

            groups.append(
                CounterfactualStateGroup(
                    starting_state_id=spec.starting_state_id,
                    split=split,
                    env_id=env_id,
                    seed=spec.seed,
                    prefix_actions=spec.prefix_actions,
                    anchor_step_id=int(group_samples[0].anchor_step_id),
                    state_bucket=spec.state_bucket,
                    s0_obs_frame_id=expected_s0_frame_id,
                    s0_diag_hash=expected_s0_diag_hash,
                    s0_diag_snapshot=ref_replay.symbolic_s0,
                    context_frame_ids=ref_replay.context_frame_ids,
                    context_actions=ref_replay.context_actions,
                    samples=tuple(group_samples),
                    num_distinct_next_frames=distinct_next_frames,
                    num_changed_actions=sum(1 for s in group_samples if s.frame_changed),
                )
            )

        store.save(mode="overwrite", backup=False)
    finally:
        store.close()
        adapter.close()

    stats = summarize_counterfactual_dataset(groups, action_spec=action_spec.to_dict())

    index_payload = {
        "version": COUNTERFACTUAL_INDEX_VERSION,
        "env_id": env_id,
        "run_id": run_id,
        "seed": resolved_seed,
        "context_length": k,
        "horizon": h,
        "continuation_actions": list(cont_acts),
        "action_space": action_spec.to_dict(),
        "train_starting_state_ids": list(train_ids),
        "val_starting_state_ids": list(val_ids),
        "train_episode_keys": [list(ek) for ek in sorted(train_episode_keys)],
        "val_episode_keys": [list(ek) for ek in sorted(val_episode_keys)],
        "groups": [g.to_dict() for g in groups],
        "samples": [s.to_dict() for s in all_samples],
    }
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")

    resolved_stats_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    return CounterfactualCollectionResult(
        output_dir=out_path,
        replay_dir=replay_dir,
        index_path=index_path,
        stats_path=resolved_stats_path,
        env_id=env_id,
        run_id=run_id,
        seed=resolved_seed,
        context_length=k,
        horizon=h,
        num_starting_states=len(groups),
        num_train_states=len(train_ids),
        num_val_states=len(val_ids),
        num_branches=len(all_samples),
        groups=tuple(groups),
        train_starting_state_ids=train_ids,
        val_starting_state_ids=val_ids,
        train_episode_keys=tuple(sorted(train_episode_keys)),
        val_episode_keys=tuple(sorted(val_episode_keys)),
        stats=stats,
    )


def summarize_counterfactual_dataset(
    groups: Sequence[CounterfactualStateGroup],
    *,
    action_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute balanced dataset coverage, action outcome diversity, and split statistics."""
    samples = [s for g in groups for s in g.samples]
    total_branches = len(samples)
    total_states = len(groups)

    split_state_counts = Counter(g.split for g in groups)
    split_branch_counts = Counter(s.split for s in samples)
    bucket_state_counts = Counter(g.state_bucket for g in groups)
    bucket_state_by_split = {
        split: dict(sorted(Counter(g.state_bucket for g in groups if g.split == split).items()))
        for split in ("train", "val")
    }

    action_counts = Counter(s.action_name for s in samples)
    action_changed_counts = Counter(s.action_name for s in samples if s.frame_changed)
    action_unique_counts = Counter(s.action_name for s in samples if s.unique_outcome_within_group)

    changed_total = sum(1 for s in samples if s.frame_changed)
    unchanged_total = total_branches - changed_total
    terminated_total = sum(1 for s in samples if s.terminated)
    truncated_total = sum(1 for s in samples if s.truncated)
    positive_reward_total = sum(1 for s in samples if s.reward > 0.0)
    distinguishable_branches = sum(1 for s in samples if s.distinguishable_from_other_actions)
    unique_outcome_branches = sum(1 for s in samples if s.unique_outcome_within_group)

    distinct_next_counts = [g.num_distinct_next_frames for g in groups]
    changed_per_group = [g.num_changed_actions for g in groups]

    train_states = {g.starting_state_id for g in groups if g.split == "train"}
    val_states = {g.starting_state_id for g in groups if g.split == "val"}
    train_seeds = {g.seed for g in groups if g.split == "train"}
    val_seeds = {g.seed for g in groups if g.split == "val"}

    per_action_stats = {}
    for act_name in sorted(action_counts.keys()):
        cnt = action_counts[act_name]
        chg = action_changed_counts[act_name]
        uniq = action_unique_counts[act_name]
        per_action_stats[act_name] = {
            "count": cnt,
            "changed_count": chg,
            "changed_fraction": chg / max(cnt, 1),
            "unchanged_fraction": (cnt - chg) / max(cnt, 1),
            "unique_outcome_within_group_count": uniq,
            "unique_outcome_within_group_fraction": uniq / max(cnt, 1),
        }

    return {
        "num_starting_states": total_states,
        "num_branches": total_branches,
        "split_starting_state_counts": dict(sorted(split_state_counts.items())),
        "split_branch_counts": dict(sorted(split_branch_counts.items())),
        "starting_state_split_disjoint": len(train_states & val_states) == 0,
        "seed_split_disjoint": len(train_seeds & val_seeds) == 0,
        "state_bucket_counts": dict(sorted(bucket_state_counts.items())),
        "state_bucket_counts_by_split": bucket_state_by_split,
        "frame_changed_count": changed_total,
        "frame_unchanged_count": unchanged_total,
        "frame_changed_fraction": changed_total / max(total_branches, 1),
        "frame_unchanged_fraction": unchanged_total / max(total_branches, 1),
        "terminated_count": terminated_total,
        "truncated_count": truncated_total,
        "positive_reward_count": positive_reward_total,
        "distinguishable_branch_count": distinguishable_branches,
        "distinguishable_branch_fraction": distinguishable_branches / max(total_branches, 1),
        "unique_outcome_branch_count": unique_outcome_branches,
        "unique_outcome_branch_fraction": unique_outcome_branches / max(total_branches, 1),
        "mean_distinct_next_frames_per_state": (
            float(np.mean(distinct_next_counts)) if distinct_next_counts else 0.0
        ),
        "min_distinct_next_frames_per_state": (
            int(min(distinct_next_counts)) if distinct_next_counts else 0
        ),
        "max_distinct_next_frames_per_state": (
            int(max(distinct_next_counts)) if distinct_next_counts else 0
        ),
        "mean_changed_actions_per_state": (
            float(np.mean(changed_per_group)) if changed_per_group else 0.0
        ),
        "per_action": per_action_stats,
        "action_space": action_spec,
    }


def load_counterfactual_index(index_path: str | Path) -> dict[str, Any]:
    """Load a persisted ``counterfactual_index.json`` file."""
    path = Path(index_path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or "samples" not in payload:
        raise ValueError(f"Invalid counterfactual index at {path}")
    return payload


def build_counterfactual_batch_from_samples(
    store: EpisodeReplayStore,
    samples: Sequence[CounterfactualSample],
    *,
    context_length: int | None = None,
    horizon: int | None = None,
) -> M2SequenceBatch:
    """Build an ``M2SequenceBatch`` anchored at each counterfactual sample's ``s_0``.

    Consumes strictly pixel observations and action tokens from ``EpisodeReplayStore``,
    never exposing diagnostic state or privileged hashes.
    """
    if not samples:
        raise ValueError("samples must be non-empty")

    k = (
        samples[0].context_length
        if context_length is None
        else _validate_non_bool_int(context_length, "context_length", minimum=1)
    )
    h = (
        samples[0].horizon
        if horizon is None
        else _validate_non_bool_int(horizon, "horizon", minimum=1)
    )

    sample_frame = store.get_frame(samples[0].s0_obs_frame_id)
    h_img, w_img, channels = sample_frame.shape
    bsz = len(samples)

    context_obs = np.zeros((bsz, k, h_img, w_img, channels), dtype=np.uint8)
    context_actions = np.zeros((bsz, max(k - 1, 0)), dtype=np.int64)
    context_mask = np.zeros((bsz, k), dtype=bool)
    rollout_actions = np.zeros((bsz, h), dtype=np.int64)
    target_obs = np.zeros((bsz, h, h_img, w_img, channels), dtype=np.uint8)
    valid_mask = np.zeros((bsz, h), dtype=bool)
    terminated = np.zeros((bsz, h), dtype=bool)
    truncated = np.zeros((bsz, h), dtype=bool)
    step_ids = np.full((bsz, h), -1, dtype=np.int64)
    ep_keys: list[EpisodeKey] = []

    for b_idx, sample in enumerate(samples):
        ep_records = store.get_episode(
            sample.episode_id, env_id=sample.env_id, run_id=sample.run_id
        )
        if not ep_records:
            raise KeyError(
                f"Episode not found in store: ({sample.env_id}, {sample.run_id}, {sample.episode_id})"
            )
        pos = sample.anchor_step_id
        if pos >= len(ep_records) or ep_records[pos].step_id != pos:
            raise ValueError(
                f"Anchor step_id={pos} out of alignment for episode {sample.episode_key}"
            )
        ep_keys.append(sample.episode_key)

        ctx_start = max(0, pos - k + 1)
        n_valid_ctx = pos - ctx_start + 1
        slot_offset = k - n_valid_ctx
        for offset in range(n_valid_ctx):
            c_rec = ep_records[ctx_start + offset]
            slot = slot_offset + offset
            context_obs[b_idx, slot] = c_rec.obs_rgb
            context_mask[b_idx, slot] = True
            if k > 1 and slot < k - 1:
                context_actions[b_idx, slot] = int(c_rec.action_token)

        n_avail = min(h, len(ep_records) - pos)
        for step_offset in range(n_avail):
            r_rec = ep_records[pos + step_offset]
            rollout_actions[b_idx, step_offset] = int(r_rec.action_token)
            target_obs[b_idx, step_offset] = r_rec.next_obs_rgb
            valid_mask[b_idx, step_offset] = True
            terminated[b_idx, step_offset] = bool(r_rec.terminated)
            truncated[b_idx, step_offset] = bool(r_rec.truncated)
            step_ids[b_idx, step_offset] = int(r_rec.step_id)

    return M2SequenceBatch(
        context_obs=torch.from_numpy(context_obs),
        context_actions=torch.from_numpy(context_actions),
        context_mask=torch.from_numpy(context_mask),
        rollout_actions=torch.from_numpy(rollout_actions),
        target_obs=torch.from_numpy(target_obs),
        valid_mask=torch.from_numpy(valid_mask),
        terminated=torch.from_numpy(terminated),
        truncated=torch.from_numpy(truncated),
        episode_keys=tuple(ep_keys),
        step_ids=torch.from_numpy(step_ids),
    )
