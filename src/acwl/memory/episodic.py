"""Episodic memory record, deduplication/eviction store, and atomic persistence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from acwl.memory.ops import (
    EpisodeKey,
    canonical_device,
    validate_episode_key,
    validate_finite_float,
    validate_int,
    validate_non_empty_str,
    validate_optional_non_empty_str,
)

_STORE_VERSION = 2
_ALLOWED_STORE_SPLITS = ("train", "online")


def outcome_similarity(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Compute cosine similarity between outcome delta keys with zero-delta static handling.

    Rules (``V3_1 §1.3``):
    - ``1.0`` when both ``||u||_2 <= 1e-6`` and ``||v||_2 <= 1e-6`` (identical static outcomes)
    - ``0.0`` when exactly one norm ``<= 1e-6`` (static vs changed transition)
    - ``clamp((u / ||u||_2) @ (v / ||v||_2), -1.0, 1.0)`` otherwise.

    Supports ``u: [D]`` against ``v: [D]`` (returns 0-D tensor) or ``v: [N, D]`` (returns ``[N]``).
    """
    if not isinstance(u, torch.Tensor) or not isinstance(v, torch.Tensor):
        raise TypeError("u and v must be torch.Tensor")
    if u.dtype != torch.float32 or v.dtype != torch.float32:
        raise TypeError(
            f"u and v must have dtype torch.float32, got {u.dtype} and {v.dtype}"
        )
    if u.device != v.device:
        raise ValueError(f"u device ({u.device}) must match v device ({v.device})")
    if u.ndim != 1 or u.shape[0] <= 0:
        raise ValueError(f"u must have shape [D] with D >= 1, got {tuple(u.shape)}")
    if v.ndim not in (1, 2) or v.shape[-1] != u.shape[0]:
        raise ValueError(
            f"v must have shape [{u.shape[0]}] or [N, {u.shape[0]}], got {tuple(v.shape)}"
        )
    if not bool(torch.isfinite(u).all().item()):
        raise ValueError("u contains NaN or Inf")
    if v.numel() > 0 and not bool(torch.isfinite(v).all().item()):
        raise ValueError("v contains NaN or Inf")

    squeeze = v.ndim == 1
    v2 = v.unsqueeze(0) if squeeze else v
    if v2.shape[0] == 0:
        return torch.empty((0,), dtype=torch.float32, device=u.device)

    u_norm = u.norm(p=2)
    v_norms = v2.norm(p=2, dim=-1)

    u_zero = u_norm <= 1e-6
    v_zero = v_norms <= 1e-6
    both_zero = u_zero & v_zero
    either_zero = u_zero | v_zero

    u_unit = u / u_norm.clamp_min(1e-8)
    v_unit = v2 / v_norms.unsqueeze(-1).clamp_min(1e-8)
    cos = torch.clamp(torch.matmul(v_unit, u_unit), -1.0, 1.0)

    out = torch.where(
        both_zero,
        torch.ones_like(cos),
        torch.where(either_zero, torch.zeros_like(cos), cos),
    )
    return out.squeeze(0) if squeeze else out


@dataclass(frozen=True)
class EpisodicMemoryRecord:
    """Immutable single episodic transition experience stored strictly in float32."""

    memory_idx: int
    env_id: str
    split_tag: Literal["train", "online"]
    episode_key: EpisodeKey
    step_id: int
    starting_state_id: str | None
    obs_frame_id: str
    next_obs_frame_id: str
    state_key: torch.Tensor
    action_token: int
    action_repeat: int
    outcome_delta_compact: torch.Tensor
    outcome_delta_key: torch.Tensor
    reward: float
    terminated: bool
    truncated: bool
    pred_error: float
    surprise: float
    salience: float
    encoder_step: int
    hit_count: int = 0
    merge_count: int = 0
    last_used_step: int = 0
    last_inserted_step: int = 0
    last_merged_step: int = 0
    last_retrieved_step: int = 0
    source_transitions: tuple[tuple[EpisodeKey, int], ...] = ()
    source_starting_state_ids: tuple[str | None, ...] = ()
    source_obs_frame_ids: tuple[str, ...] = ()
    source_next_obs_frame_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "memory_idx", validate_int(self.memory_idx, "memory_idx", min_value=0)
        )
        validate_non_empty_str(self.env_id, "env_id")
        if not isinstance(self.split_tag, str):
            raise TypeError(
                f"split_tag must be a str, got {type(self.split_tag).__name__}"
            )
        if self.split_tag not in _ALLOWED_STORE_SPLITS:
            raise ValueError(
                f"split_tag must be one of {_ALLOWED_STORE_SPLITS}, got {self.split_tag!r}"
            )
        ep_key = validate_episode_key(self.episode_key, "episode_key")
        if ep_key[0] != self.env_id:
            raise ValueError(
                f"episode_key[0] ({ep_key[0]!r}) must match env_id ({self.env_id!r})"
            )
        object.__setattr__(self, "episode_key", ep_key)
        object.__setattr__(
            self, "step_id", validate_int(self.step_id, "step_id", min_value=0)
        )
        validate_optional_non_empty_str(self.starting_state_id, "starting_state_id")
        validate_non_empty_str(self.obs_frame_id, "obs_frame_id")
        validate_non_empty_str(self.next_obs_frame_id, "next_obs_frame_id")

        object.__setattr__(
            self,
            "action_token",
            validate_int(self.action_token, "action_token", min_value=0),
        )
        object.__setattr__(
            self,
            "action_repeat",
            validate_int(self.action_repeat, "action_repeat", min_value=1),
        )
        object.__setattr__(
            self, "reward", validate_finite_float(self.reward, "reward")
        )
        if not isinstance(self.terminated, bool):
            raise TypeError(
                f"terminated must be a bool, got {type(self.terminated).__name__}"
            )
        if not isinstance(self.truncated, bool):
            raise TypeError(
                f"truncated must be a bool, got {type(self.truncated).__name__}"
            )
        object.__setattr__(
            self,
            "pred_error",
            validate_finite_float(self.pred_error, "pred_error", min_value=0.0),
        )
        object.__setattr__(
            self, "surprise", validate_finite_float(self.surprise, "surprise")
        )
        object.__setattr__(
            self,
            "salience",
            validate_finite_float(self.salience, "salience", min_value=0.0),
        )
        object.__setattr__(
            self,
            "encoder_step",
            validate_int(self.encoder_step, "encoder_step", min_value=0),
        )
        object.__setattr__(
            self, "hit_count", validate_int(self.hit_count, "hit_count", min_value=0)
        )
        object.__setattr__(
            self,
            "merge_count",
            validate_int(self.merge_count, "merge_count", min_value=0),
        )
        object.__setattr__(
            self,
            "last_used_step",
            validate_int(self.last_used_step, "last_used_step", min_value=0),
        )
        object.__setattr__(
            self,
            "last_inserted_step",
            validate_int(self.last_inserted_step, "last_inserted_step", min_value=0),
        )
        object.__setattr__(
            self,
            "last_merged_step",
            validate_int(self.last_merged_step, "last_merged_step", min_value=0),
        )
        object.__setattr__(
            self,
            "last_retrieved_step",
            validate_int(self.last_retrieved_step, "last_retrieved_step", min_value=0),
        )
        if not isinstance(self.source_transitions, tuple):
            object.__setattr__(self, "source_transitions", tuple(self.source_transitions))
        if not isinstance(self.source_starting_state_ids, tuple):
            object.__setattr__(
                self, "source_starting_state_ids", tuple(self.source_starting_state_ids)
            )
        if not isinstance(self.source_obs_frame_ids, tuple):
            object.__setattr__(
                self, "source_obs_frame_ids", tuple(self.source_obs_frame_ids)
            )
        if not isinstance(self.source_next_obs_frame_ids, tuple):
            object.__setattr__(
                self, "source_next_obs_frame_ids", tuple(self.source_next_obs_frame_ids)
            )
        if len(self.source_transitions) == 0:
            object.__setattr__(
                self, "source_transitions", ((ep_key, self.step_id),)
            )
            object.__setattr__(
                self, "source_starting_state_ids", (self.starting_state_id,)
            )
            object.__setattr__(
                self, "source_obs_frame_ids", (self.obs_frame_id,)
            )
            object.__setattr__(
                self, "source_next_obs_frame_ids", (self.next_obs_frame_id,)
            )
        n_src = len(self.source_transitions)
        if (
            len(self.source_starting_state_ids) != n_src
            or len(self.source_obs_frame_ids) != n_src
            or len(self.source_next_obs_frame_ids) != n_src
        ):
            raise ValueError(
                "All source_* provenance tuples must have equal length matching source_transitions"
            )

        for name, tensor, expected_ndim in (
            ("state_key", self.state_key, 1),
            ("outcome_delta_compact", self.outcome_delta_compact, 2),
            ("outcome_delta_key", self.outcome_delta_key, 1),
        ):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
                )
            if tensor.dtype != torch.float32:
                raise TypeError(
                    f"{name} must have dtype torch.float32, got {tensor.dtype}"
                )
            if tensor.requires_grad:
                raise ValueError(f"{name} must have requires_grad == False")
            if tensor.ndim != expected_ndim or any(d <= 0 for d in tensor.shape):
                raise ValueError(
                    f"{name} must have positive rank-{expected_ndim} shape, got {tuple(tensor.shape)}"
                )
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"{name} contains NaN or Inf")

        if (
            self.state_key.device != self.outcome_delta_compact.device
            or self.state_key.device != self.outcome_delta_key.device
        ):
            raise ValueError(
                "state_key, outcome_delta_compact, and outcome_delta_key must share the same device"
            )

        if self.outcome_delta_key.numel() != self.outcome_delta_compact.numel():
            raise ValueError(
                f"outcome_delta_key numel ({self.outcome_delta_key.numel()}) must match "
                f"outcome_delta_compact numel ({self.outcome_delta_compact.numel()})"
            )

        sk_norm = float(self.state_key.norm(p=2).item())
        if abs(sk_norm - 1.0) > 1e-4:
            raise ValueError(
                f"state_key must be unit L2-normalized (||state_key||_2={sk_norm:.6f})"
            )

        compact_norm = float(self.outcome_delta_compact.norm(p=2).item())
        key_norm = float(self.outcome_delta_key.norm(p=2).item())
        if compact_norm <= 1e-6:
            if key_norm > 1e-6:
                raise ValueError(
                    f"outcome_delta_key must be exact zero vector when compact delta norm <= 1e-6, "
                    f"got key_norm={key_norm:.6f}"
                )
        elif abs(key_norm - 1.0) > 1e-4:
            raise ValueError(
                f"outcome_delta_key must be unit L2-normalized when compact delta is non-zero, "
                f"got key_norm={key_norm:.6f}"
            )

        object.__setattr__(self, "state_key", self.state_key.detach().clone())
        object.__setattr__(
            self, "outcome_delta_compact", self.outcome_delta_compact.detach().clone()
        )
        object.__setattr__(
            self, "outcome_delta_key", self.outcome_delta_key.detach().clone()
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EpisodicMemoryRecord):
            return NotImplemented
        return (
            self.memory_idx == other.memory_idx
            and self.env_id == other.env_id
            and self.split_tag == other.split_tag
            and self.episode_key == other.episode_key
            and self.step_id == other.step_id
            and self.starting_state_id == other.starting_state_id
            and self.obs_frame_id == other.obs_frame_id
            and self.next_obs_frame_id == other.next_obs_frame_id
            and self.action_token == other.action_token
            and self.action_repeat == other.action_repeat
            and self.reward == other.reward
            and self.terminated == other.terminated
            and self.truncated == other.truncated
            and self.pred_error == other.pred_error
            and self.surprise == other.surprise
            and self.salience == other.salience
            and self.encoder_step == other.encoder_step
            and self.hit_count == other.hit_count
            and self.merge_count == other.merge_count
            and self.last_used_step == other.last_used_step
            and self.last_inserted_step == other.last_inserted_step
            and self.last_merged_step == other.last_merged_step
            and self.last_retrieved_step == other.last_retrieved_step
            and self.source_transitions == other.source_transitions
            and self.source_starting_state_ids == other.source_starting_state_ids
            and self.source_obs_frame_ids == other.source_obs_frame_ids
            and self.source_next_obs_frame_ids == other.source_next_obs_frame_ids
            and self.state_key.device == other.state_key.device
            and self.outcome_delta_compact.device == other.outcome_delta_compact.device
            and self.outcome_delta_key.device == other.outcome_delta_key.device
            and torch.equal(self.state_key, other.state_key)
            and torch.equal(self.outcome_delta_compact, other.outcome_delta_compact)
            and torch.equal(self.outcome_delta_key, other.outcome_delta_key)
        )


def _validate_allowed_splits(
    allowed_splits: Sequence[str],
) -> tuple[Literal["train", "online"], ...]:
    if isinstance(allowed_splits, (str, bytes, bytearray)) or not isinstance(
        allowed_splits, Sequence
    ):
        raise TypeError(
            f"allowed_splits must be a sequence of split tags, got {type(allowed_splits).__name__}"
        )
    if len(allowed_splits) == 0:
        raise ValueError("allowed_splits must be non-empty")
    out: list[Literal["train", "online"]] = []
    for item in allowed_splits:
        if not isinstance(item, str):
            raise TypeError(
                f"allowed_splits elements must be str, got {type(item).__name__}"
            )
        if item not in _ALLOWED_STORE_SPLITS:
            raise ValueError(
                f"allowed_splits cannot include {item!r}; only {_ALLOWED_STORE_SPLITS} are allowed"
            )
        if item not in out:
            out.append(item)  # type: ignore[arg-type]
    return tuple(out)


def _validate_eviction_weights(
    weights: Sequence[float],
) -> tuple[float, float, float, float]:
    if isinstance(weights, (str, bytes, bytearray)) or not isinstance(weights, Sequence):
        raise TypeError(
            f"eviction_weights must be a 4-tuple of floats, got {type(weights).__name__}"
        )
    if len(weights) != 4:
        raise ValueError(
            f"eviction_weights must have length 4, got {len(weights)}"
        )
    return (
        validate_finite_float(weights[0], "eviction_weights[0]", min_value=0.0),
        validate_finite_float(weights[1], "eviction_weights[1]", min_value=0.0),
        validate_finite_float(weights[2], "eviction_weights[2]", min_value=0.0),
        validate_finite_float(weights[3], "eviction_weights[3]", min_value=0.0),
    )


class _StringInterner:
    """Bidirectional interning table mapping hashable provenance keys to non-negative ints."""

    def __init__(self) -> None:
        self._to_id: dict[Any, int] = {}

    def get_or_add(self, key: Any) -> int:
        existing = self._to_id.get(key)
        if existing is not None:
            return existing
        new_id = len(self._to_id)
        self._to_id[key] = new_id
        return new_id

    def lookup(self, key: Any) -> int:
        return self._to_id.get(key, -2)


class EpisodicMemoryStore:
    """Fixed-capacity episodic transition store with R2 dedup/eviction, R3 device layout, and R6 split isolation."""

    def __init__(
        self,
        *,
        capacity: int = 4096,
        latent_dim: int = 128,
        key_grid_size: Literal[2, 4] | int = 2,
        value_grid_size: int = 2,
        num_actions: int = 7,
        allowed_splits: tuple[Literal["train", "online"], ...] = ("train",),
        allow_online_records: bool = False,
        tau_dedup: float = 0.97,
        tau_outcome_dedup: float = 0.95,
        tau_insert: float = 0.0,
        diversity_fraction: float = 0.25,
        eviction_weights: tuple[float, float, float, float] = (1.0, 0.25, 0.5, 0.2),
        max_sources_per_record: int = 16,
        seed: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.capacity: int = validate_int(capacity, "capacity", min_value=1)
        self.latent_dim: int = validate_int(latent_dim, "latent_dim", min_value=1)
        self.key_grid_size: int = validate_int(
            key_grid_size, "key_grid_size", min_value=1
        )
        self.value_grid_size: int = validate_int(
            value_grid_size, "value_grid_size", min_value=1
        )
        self.num_actions: int = validate_int(num_actions, "num_actions", min_value=1)
        self.allowed_splits: tuple[Literal["train", "online"], ...] = (
            _validate_allowed_splits(allowed_splits)
        )
        if not isinstance(allow_online_records, bool):
            raise TypeError(
                f"allow_online_records must be a bool, got {type(allow_online_records).__name__}"
            )
        self.allow_online_records: bool = allow_online_records
        self.tau_dedup: float = validate_finite_float(
            tau_dedup, "tau_dedup", min_value=-1.0, max_value=1.0
        )
        self.tau_outcome_dedup: float = validate_finite_float(
            tau_outcome_dedup, "tau_outcome_dedup", min_value=-1.0, max_value=1.0
        )
        self.tau_insert: float = validate_finite_float(tau_insert, "tau_insert")
        self.diversity_fraction: float = validate_finite_float(
            diversity_fraction,
            "diversity_fraction",
            min_value=0.0,
            max_value=1.0,
            upper_open=True,
        )
        self.eviction_weights: tuple[float, float, float, float] = (
            _validate_eviction_weights(eviction_weights)
        )
        self.max_sources_per_record: int = validate_int(
            max_sources_per_record, "max_sources_per_record", min_value=1
        )
        self.seed: int = validate_int(seed, "seed")
        self.device: torch.device = canonical_device(device)

        self.key_dim: int = (self.key_grid_size ** 2) * self.latent_dim
        self.value_num_tokens: int = self.value_grid_size ** 2
        self._outcome_key_dim: int = self.value_num_tokens * self.latent_dim

        self._size: int = 0
        self.logical_clock: int = 0
        self.eviction_count: int = 0
        self.duplicate_rejected_count: int = 0

        # Hot retrieval buffers on self.device (CPU or MPS).
        self._state_keys = torch.zeros(
            (self.capacity, self.key_dim), dtype=torch.float32, device=self.device
        )
        self._outcome_deltas = torch.zeros(
            (self.capacity, self.value_num_tokens, self.latent_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self._action_tokens = torch.zeros(
            (self.capacity,), dtype=torch.int64, device=self.device
        )
        self._action_repeats = torch.zeros(
            (self.capacity,), dtype=torch.int64, device=self.device
        )
        self._surprise = torch.zeros(
            (self.capacity,), dtype=torch.float32, device=self.device
        )
        self._last_used_step = torch.zeros(
            (self.capacity,), dtype=torch.int64, device=self.device
        )
        self._step_ids = torch.zeros(
            (self.capacity,), dtype=torch.int64, device=self.device
        )

        # Vectorized provenance intern-code mirrors on self.device for fast structural masking.
        self._split_codes = torch.zeros(
            (self.capacity,), dtype=torch.int64, device=self.device
        )
        self._env_codes = torch.full(
            (self.capacity,), -1, dtype=torch.int64, device=self.device
        )
        self._episode_codes = torch.full(
            (self.capacity,), -1, dtype=torch.int64, device=self.device
        )
        self._start_state_codes = torch.full(
            (self.capacity,), -1, dtype=torch.int64, device=self.device
        )
        self._obs_frame_codes = torch.full(
            (self.capacity,), -1, dtype=torch.int64, device=self.device
        )
        self._next_obs_frame_codes = torch.full(
            (self.capacity,), -1, dtype=torch.int64, device=self.device
        )
        # Multi-source bounded provenance intern-code mirrors on self.device (R1).
        self._source_episode_codes = torch.full(
            (self.capacity, self.max_sources_per_record),
            -1,
            dtype=torch.int64,
            device=self.device,
        )
        self._source_step_ids = torch.full(
            (self.capacity, self.max_sources_per_record),
            -1,
            dtype=torch.int64,
            device=self.device,
        )
        self._source_start_state_codes = torch.full(
            (self.capacity, self.max_sources_per_record),
            -1,
            dtype=torch.int64,
            device=self.device,
        )
        self._source_obs_frame_codes = torch.full(
            (self.capacity, self.max_sources_per_record),
            -1,
            dtype=torch.int64,
            device=self.device,
        )
        self._source_next_obs_frame_codes = torch.full(
            (self.capacity, self.max_sources_per_record),
            -1,
            dtype=torch.int64,
            device=self.device,
        )
        self._source_counts = torch.zeros(
            (self.capacity,), dtype=torch.int64, device=self.device
        )

        # Canonical CPU buffers (V3_2 R3: outcome_delta_keys ALWAYS on CPU).
        self._state_keys_cpu = torch.zeros(
            (self.capacity, self.key_dim), dtype=torch.float32, device="cpu"
        )
        self._outcome_delta_keys = torch.zeros(
            (self.capacity, self._outcome_key_dim), dtype=torch.float32, device="cpu"
        )
        self._action_tokens_cpu = torch.zeros(
            (self.capacity,), dtype=torch.int64, device="cpu"
        )
        self._action_repeats_cpu = torch.zeros(
            (self.capacity,), dtype=torch.int64, device="cpu"
        )
        self._step_ids_cpu = torch.zeros(
            (self.capacity,), dtype=torch.int64, device="cpu"
        )
        self._encoder_step_cpu = torch.zeros(
            (self.capacity,), dtype=torch.int64, device="cpu"
        )
        self._hit_count_cpu = torch.zeros(
            (self.capacity,), dtype=torch.int64, device="cpu"
        )
        self._merge_count_cpu = torch.zeros(
            (self.capacity,), dtype=torch.int64, device="cpu"
        )
        self._last_used_step_cpu = torch.zeros(
            (self.capacity,), dtype=torch.int64, device="cpu"
        )
        self._last_inserted_step_cpu = torch.zeros(
            (self.capacity,), dtype=torch.int64, device="cpu"
        )
        self._last_merged_step_cpu = torch.zeros(
            (self.capacity,), dtype=torch.int64, device="cpu"
        )
        self._last_retrieved_step_cpu = torch.zeros(
            (self.capacity,), dtype=torch.int64, device="cpu"
        )
        self._rewards_cpu = torch.zeros(
            (self.capacity,), dtype=torch.float32, device="cpu"
        )
        self._pred_error_cpu = torch.zeros(
            (self.capacity,), dtype=torch.float32, device="cpu"
        )
        self._surprise_cpu = torch.zeros(
            (self.capacity,), dtype=torch.float32, device="cpu"
        )
        self._salience_cpu = torch.zeros(
            (self.capacity,), dtype=torch.float32, device="cpu"
        )
        self._terminated_cpu = torch.zeros(
            (self.capacity,), dtype=torch.bool, device="cpu"
        )
        self._truncated_cpu = torch.zeros(
            (self.capacity,), dtype=torch.bool, device="cpu"
        )

        self._env_ids: list[str] = []
        self._split_tags: list[Literal["train", "online"]] = []
        self._episode_keys: list[EpisodeKey] = []
        self._starting_state_ids: list[str | None] = []
        self._obs_frame_ids: list[str] = []
        self._next_obs_frame_ids: list[str] = []

        # Bounded per-record multi-source provenance (R1).
        self._slot_source_transitions: list[list[tuple[EpisodeKey, int]]] = []
        self._slot_source_starting_state_ids: list[list[str | None]] = []
        self._slot_source_obs_frame_ids: list[list[str]] = []
        self._slot_source_next_obs_frame_ids: list[list[str]] = []

        self._seen_transitions: dict[tuple[EpisodeKey, int], int] = {}

        self._env_intern = _StringInterner()
        self._episode_intern = _StringInterner()
        self._start_state_intern = _StringInterner()
        self._frame_intern = _StringInterner()

    def __len__(self) -> int:
        return self._size

    def to(self, device: torch.device | str) -> EpisodicMemoryStore:
        """Move hot retrieval tensors to ``device`` while keeping ``outcome_delta_keys`` on CPU (R3)."""
        target = canonical_device(device)
        if target == self.device:
            return self
        self.device = target
        self._state_keys = self._state_keys.to(target)
        self._outcome_deltas = self._outcome_deltas.to(target)
        self._action_tokens = self._action_tokens.to(target)
        self._action_repeats = self._action_repeats.to(target)
        self._surprise = self._surprise.to(target)
        self._last_used_step = self._last_used_step.to(target)
        self._step_ids = self._step_ids.to(target)
        self._split_codes = self._split_codes.to(target)
        self._env_codes = self._env_codes.to(target)
        self._episode_codes = self._episode_codes.to(target)
        self._start_state_codes = self._start_state_codes.to(target)
        self._obs_frame_codes = self._obs_frame_codes.to(target)
        self._next_obs_frame_codes = self._next_obs_frame_codes.to(target)
        self._source_episode_codes = self._source_episode_codes.to(target)
        self._source_step_ids = self._source_step_ids.to(target)
        self._source_start_state_codes = self._source_start_state_codes.to(target)
        self._source_obs_frame_codes = self._source_obs_frame_codes.to(target)
        self._source_next_obs_frame_codes = self._source_next_obs_frame_codes.to(target)
        self._source_counts = self._source_counts.to(target)
        return self

    def state_keys_view(self) -> torch.Tensor:
        return self._state_keys[: self._size]

    @property
    def state_keys(self) -> torch.Tensor:
        """Read-only view of stored unit state keys ``[size, D_k]`` on ``self.device``."""
        return self._state_keys[: self._size]

    def outcome_deltas_view(self) -> torch.Tensor:
        return self._outcome_deltas[: self._size]

    @property
    def outcome_deltas(self) -> torch.Tensor:
        """Read-only view of stored compact outcome deltas ``[size, N_mem, D]`` on ``self.device``."""
        return self._outcome_deltas[: self._size]

    @property
    def outcome_delta_keys(self) -> torch.Tensor:
        """Read-only view of stored outcome delta keys ``[size, N_mem * D]`` on CPU (R3)."""
        return self._outcome_delta_keys[: self._size]

    def action_tokens_view(self) -> torch.Tensor:
        return self._action_tokens[: self._size]

    @property
    def action_tokens(self) -> torch.Tensor:
        return self._action_tokens[: self._size]

    def action_repeats_view(self) -> torch.Tensor:
        return self._action_repeats[: self._size]

    @property
    def action_repeats(self) -> torch.Tensor:
        return self._action_repeats[: self._size]

    def surprise_view(self) -> torch.Tensor:
        return self._surprise[: self._size]

    @property
    def surprise(self) -> torch.Tensor:
        return self._surprise[: self._size]

    def last_used_step_view(self) -> torch.Tensor:
        return self._last_used_step[: self._size]

    @property
    def last_used_step(self) -> torch.Tensor:
        return self._last_used_step[: self._size]

    @property
    def hit_count(self) -> torch.Tensor:
        return self._hit_count_cpu[: self._size]

    @property
    def merge_count(self) -> torch.Tensor:
        return self._merge_count_cpu[: self._size]

    @property
    def last_inserted_step(self) -> torch.Tensor:
        return self._last_inserted_step_cpu[: self._size]

    @property
    def last_merged_step(self) -> torch.Tensor:
        return self._last_merged_step_cpu[: self._size]

    @property
    def last_retrieved_step(self) -> torch.Tensor:
        return self._last_retrieved_step_cpu[: self._size]

    def step_ids_view(self) -> torch.Tensor:
        return self._step_ids[: self._size]

    @property
    def step_ids(self) -> torch.Tensor:
        return self._step_ids[: self._size]

    def intern_codes_view(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        n = self._size
        return (
            self._split_codes[:n],
            self._env_codes[:n],
            self._episode_codes[:n],
            self._start_state_codes[:n],
            self._obs_frame_codes[:n],
            self._next_obs_frame_codes[:n],
        )

    def source_provenance_codes_view(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        n = self._size
        return (
            self._source_episode_codes[:n],
            self._source_step_ids[:n],
            self._source_start_state_codes[:n],
            self._source_obs_frame_codes[:n],
            self._source_next_obs_frame_codes[:n],
        )

    def lookup_env_code(self, env_id: str) -> int:
        return self._env_intern.lookup(env_id)

    def lookup_episode_code(self, episode_key: EpisodeKey) -> int:
        return self._episode_intern.lookup(episode_key)

    def lookup_start_state_code(self, starting_state_id: str | None) -> int:
        if starting_state_id is None:
            return -1
        return self._start_state_intern.lookup(starting_state_id)

    def lookup_frame_code(self, frame_id: str) -> int:
        return self._frame_intern.lookup(frame_id)

    def hit_count_snapshot(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return detached CPU clones of active ``(hit_count, last_used_step)`` for immutability audits."""
        n = self._size
        return (
            self._hit_count_cpu[:n].clone(),
            self._last_used_step_cpu[:n].clone(),
        )

    def _compute_priority(
        self,
        *,
        surprise: float,
        hit_count: int,
        last_used_step: int,
        reward: float,
        terminated: bool,
        c_clk: int,
        max_age: int,
    ) -> float:
        w_s, w_u, w_rew, w_lru = self.eviction_weights
        raw_age = max(0, c_clk - last_used_step)
        age_norm = float(raw_age) / float(max_age)
        rew_flag = 1.0 if (abs(reward) > 0.0 or terminated) else 0.0
        return (
            w_s * surprise
            + w_u * math.log1p(hit_count)
            + w_rew * rew_flag
            - w_lru * age_norm
        )

    def _write_slot(
        self,
        slot: int,
        *,
        env_id: str,
        split_tag: Literal["train", "online"],
        episode_key: EpisodeKey,
        step_id: int,
        starting_state_id: str | None,
        obs_frame_id: str,
        next_obs_frame_id: str,
        sk_cpu: torch.Tensor,
        action_token: int,
        action_repeat: int,
        delta_cpu: torch.Tensor,
        delta_key_cpu: torch.Tensor,
        reward: float,
        terminated: bool,
        truncated: bool,
        pred_error: float,
        surprise: float,
        salience: float,
        encoder_step: int,
        hit_count: int,
        merge_count: int,
        last_used_step: int,
        last_inserted_step: int,
        last_merged_step: int,
        last_retrieved_step: int,
        is_append: bool,
    ) -> None:
        self._state_keys_cpu[slot].copy_(sk_cpu)
        self._outcome_delta_keys[slot].copy_(delta_key_cpu)
        self._action_tokens_cpu[slot] = action_token
        self._action_repeats_cpu[slot] = action_repeat
        self._step_ids_cpu[slot] = step_id
        self._encoder_step_cpu[slot] = encoder_step
        self._hit_count_cpu[slot] = hit_count
        self._merge_count_cpu[slot] = merge_count
        self._last_used_step_cpu[slot] = last_used_step
        self._last_inserted_step_cpu[slot] = last_inserted_step
        self._last_merged_step_cpu[slot] = last_merged_step
        self._last_retrieved_step_cpu[slot] = last_retrieved_step
        self._rewards_cpu[slot] = reward
        self._pred_error_cpu[slot] = pred_error
        self._surprise_cpu[slot] = surprise
        self._salience_cpu[slot] = salience
        self._terminated_cpu[slot] = terminated
        self._truncated_cpu[slot] = truncated

        self._state_keys[slot].copy_(sk_cpu.to(self.device))
        self._outcome_deltas[slot].copy_(delta_cpu.to(self.device))
        self._action_tokens[slot] = action_token
        self._action_repeats[slot] = action_repeat
        self._surprise[slot] = surprise
        self._last_used_step[slot] = last_used_step
        self._step_ids[slot] = step_id

        split_code = 0 if split_tag == "train" else 1
        env_code = self._env_intern.get_or_add(env_id)
        ep_code = self._episode_intern.get_or_add(episode_key)
        start_code = (
            -1
            if starting_state_id is None
            else self._start_state_intern.get_or_add(starting_state_id)
        )
        obs_code = self._frame_intern.get_or_add(obs_frame_id)
        next_obs_code = self._frame_intern.get_or_add(next_obs_frame_id)

        self._split_codes[slot] = split_code
        self._env_codes[slot] = env_code
        self._episode_codes[slot] = ep_code
        self._start_state_codes[slot] = start_code
        self._obs_frame_codes[slot] = obs_code
        self._next_obs_frame_codes[slot] = next_obs_code

        self._source_episode_codes[slot].fill_(-1)
        self._source_step_ids[slot].fill_(-1)
        self._source_start_state_codes[slot].fill_(-1)
        self._source_obs_frame_codes[slot].fill_(-1)
        self._source_next_obs_frame_codes[slot].fill_(-1)
        self._source_episode_codes[slot, 0] = ep_code
        self._source_step_ids[slot, 0] = step_id
        self._source_start_state_codes[slot, 0] = start_code
        self._source_obs_frame_codes[slot, 0] = obs_code
        self._source_next_obs_frame_codes[slot, 0] = next_obs_code
        self._source_counts[slot] = 1

        src_trans = [(episode_key, step_id)]
        src_starts = [starting_state_id]
        src_obs = [obs_frame_id]
        src_next_obs = [next_obs_frame_id]

        if is_append:
            self._env_ids.append(env_id)
            self._split_tags.append(split_tag)
            self._episode_keys.append(episode_key)
            self._starting_state_ids.append(starting_state_id)
            self._obs_frame_ids.append(obs_frame_id)
            self._next_obs_frame_ids.append(next_obs_frame_id)
            self._slot_source_transitions.append(src_trans)
            self._slot_source_starting_state_ids.append(src_starts)
            self._slot_source_obs_frame_ids.append(src_obs)
            self._slot_source_next_obs_frame_ids.append(src_next_obs)
        else:
            self._env_ids[slot] = env_id
            self._split_tags[slot] = split_tag
            self._episode_keys[slot] = episode_key
            self._starting_state_ids[slot] = starting_state_id
            self._obs_frame_ids[slot] = obs_frame_id
            self._next_obs_frame_ids[slot] = next_obs_frame_id
            self._slot_source_transitions[slot] = src_trans
            self._slot_source_starting_state_ids[slot] = src_starts
            self._slot_source_obs_frame_ids[slot] = src_obs
            self._slot_source_next_obs_frame_ids[slot] = src_next_obs

    def _append_source_provenance(
        self,
        slot: int,
        *,
        episode_key: EpisodeKey,
        step_id: int,
        starting_state_id: str | None,
        obs_frame_id: str,
        next_obs_frame_id: str,
    ) -> None:
        """Append a contributing source identity to an existing canonical slot (R1)."""
        src_pos = len(self._slot_source_transitions[slot])
        if src_pos >= self.max_sources_per_record:
            raise RuntimeError(
                f"Provenance capacity ({self.max_sources_per_record}) exhausted for slot {slot}"
            )
        ep_code = self._episode_intern.get_or_add(episode_key)
        start_code = (
            -1
            if starting_state_id is None
            else self._start_state_intern.get_or_add(starting_state_id)
        )
        obs_code = self._frame_intern.get_or_add(obs_frame_id)
        next_obs_code = self._frame_intern.get_or_add(next_obs_frame_id)

        self._source_episode_codes[slot, src_pos] = ep_code
        self._source_step_ids[slot, src_pos] = step_id
        self._source_start_state_codes[slot, src_pos] = start_code
        self._source_obs_frame_codes[slot, src_pos] = obs_code
        self._source_next_obs_frame_codes[slot, src_pos] = next_obs_code
        self._source_counts[slot] = src_pos + 1

        self._slot_source_transitions[slot].append((episode_key, step_id))
        self._slot_source_starting_state_ids[slot].append(starting_state_id)
        self._slot_source_obs_frame_ids[slot].append(obs_frame_id)
        self._slot_source_next_obs_frame_ids[slot].append(next_obs_frame_id)

    @torch.no_grad()
    def add(
        self,
        *,
        env_id: str,
        split_tag: Literal["train", "online"],
        episode_key: EpisodeKey,
        step_id: int,
        starting_state_id: str | None,
        obs_frame_id: str,
        next_obs_frame_id: str,
        state_key: torch.Tensor,
        action_token: int,
        action_repeat: int,
        outcome_delta_compact: torch.Tensor,
        reward: float,
        terminated: bool,
        truncated: bool,
        pred_error: float,
        surprise: float,
        salience: float,
        encoder_step: int,
        current_step: int | None = None,
        force_insert: bool = False,
    ) -> Literal["inserted", "merged", "skipped_low_priority"]:
        """Insert, merge, or priority-filter a single transition under R1/R4/R5/R6 rules.

        Note: ``current_step`` is deprecated and ignored in favor of the store's
        monotonic ``logical_clock`` (validated only if provided).
        """
        env_val = validate_non_empty_str(env_id, "env_id")
        if not isinstance(split_tag, str):
            raise TypeError(
                f"split_tag must be a str, got {type(split_tag).__name__}"
            )
        if split_tag not in _ALLOWED_STORE_SPLITS:
            raise ValueError(
                f"split_tag must be one of {_ALLOWED_STORE_SPLITS} (val/test rejected), got {split_tag!r}"
            )
        if split_tag == "online" and not (
            self.allow_online_records and "online" in self.allowed_splits
        ):
            raise ValueError(
                "split_tag='online' requires allow_online_records=True and 'online' in allowed_splits"
            )
        if split_tag not in self.allowed_splits:
            raise ValueError(
                f"split_tag={split_tag!r} is not permitted by allowed_splits={self.allowed_splits}"
            )

        ep_key = validate_episode_key(episode_key, "episode_key")
        if ep_key[0] != env_val:
            raise ValueError(
                f"episode_key[0] ({ep_key[0]!r}) must match env_id ({env_val!r})"
            )
        step_val = validate_int(step_id, "step_id", min_value=0)
        start_val = validate_optional_non_empty_str(
            starting_state_id, "starting_state_id"
        )
        obs_id = validate_non_empty_str(obs_frame_id, "obs_frame_id")
        next_obs_id = validate_non_empty_str(next_obs_frame_id, "next_obs_frame_id")

        act_tok = validate_int(
            action_token, "action_token", min_value=0, max_value=self.num_actions - 1
        )
        act_rep = validate_int(action_repeat, "action_repeat", min_value=1)
        rew_val = validate_finite_float(reward, "reward")
        if not isinstance(terminated, bool):
            raise TypeError(
                f"terminated must be a bool, got {type(terminated).__name__}"
            )
        if not isinstance(truncated, bool):
            raise TypeError(
                f"truncated must be a bool, got {type(truncated).__name__}"
            )
        err_val = validate_finite_float(pred_error, "pred_error", min_value=0.0)
        surp_val = validate_finite_float(surprise, "surprise")
        sal_val = validate_finite_float(salience, "salience", min_value=0.0)
        enc_step = validate_int(encoder_step, "encoder_step", min_value=0)
        if current_step is not None:
            validate_int(current_step, "current_step", min_value=0)
        if not isinstance(force_insert, bool):
            raise TypeError(
                f"force_insert must be a bool, got {type(force_insert).__name__}"
            )

        if not isinstance(state_key, torch.Tensor):
            raise TypeError(
                f"state_key must be a torch.Tensor, got {type(state_key).__name__}"
            )
        if state_key.dtype != torch.float32:
            raise TypeError(
                f"state_key must have dtype torch.float32, got {state_key.dtype}"
            )
        if state_key.shape != (self.key_dim,):
            raise ValueError(
                f"state_key must have shape {(self.key_dim,)}, got {tuple(state_key.shape)}"
            )
        if not bool(torch.isfinite(state_key).all().item()):
            raise ValueError("state_key contains NaN or Inf")

        if not isinstance(outcome_delta_compact, torch.Tensor):
            raise TypeError(
                f"outcome_delta_compact must be a torch.Tensor, got {type(outcome_delta_compact).__name__}"
            )
        if outcome_delta_compact.dtype != torch.float32:
            raise TypeError(
                f"outcome_delta_compact must have dtype torch.float32, got {outcome_delta_compact.dtype}"
            )
        expected_delta_shape = (self.value_num_tokens, self.latent_dim)
        if outcome_delta_compact.shape != expected_delta_shape:
            raise ValueError(
                f"outcome_delta_compact must have shape {expected_delta_shape}, "
                f"got {tuple(outcome_delta_compact.shape)}"
            )
        if not bool(torch.isfinite(outcome_delta_compact).all().item()):
            raise ValueError("outcome_delta_compact contains NaN or Inf")

        sk_cpu = state_key.detach().to(device="cpu", dtype=torch.float32).clone()
        sk_norm = float(sk_cpu.norm(p=2).item())
        if abs(sk_norm - 1.0) > 1e-3:
            raise ValueError(
                f"state_key must be unit L2-normalized (||state_key||_2={sk_norm:.6f})"
            )

        delta_cpu = (
            outcome_delta_compact.detach()
            .to(device="cpu", dtype=torch.float32)
            .clone()
        )
        flat_delta = delta_cpu.reshape(-1)
        d_norm = float(flat_delta.norm(p=2).item())
        delta_key_cpu = (
            flat_delta / d_norm if d_norm > 1e-6 else torch.zeros_like(flat_delta)
        )

        # Step 1: Duplicate (episode_key, step_id) rejection (always enforced, even with force_insert=True).
        if (ep_key, step_val) in self._seen_transitions:
            self.duplicate_rejected_count += 1
            raise ValueError(
                f"Transition (episode_key={ep_key}, step_id={step_val}) already exists in store"
            )
        c_clk = self.logical_clock + 1

        # Step 2: Candidate group & duplicate merging (skipped when force_insert=True under R4).
        cur_size = self._size
        cand_indices = [
            idx
            for idx in range(cur_size)
            if (
                self._env_ids[idx] == env_val
                and self._split_tags[idx] == split_tag
                and int(self._action_tokens_cpu[idx].item()) == act_tok
                and int(self._action_repeats_cpu[idx].item()) == act_rep
            )
        ]

        has_conflicting_outcome = False
        if (not force_insert) and cand_indices:
            idx_tensor = torch.tensor(cand_indices, dtype=torch.long, device="cpu")
            s_state = torch.clamp(
                torch.matmul(self._state_keys_cpu[idx_tensor], sk_cpu), -1.0, 1.0
            )
            s_outcome = outcome_similarity(
                delta_key_cpu, self._outcome_delta_keys[idx_tensor]
            )
            state_match = s_state >= self.tau_dedup
            outcome_match = s_outcome >= self.tau_outcome_dedup
            has_cap_mask = torch.tensor(
                [
                    len(self._slot_source_transitions[idx]) < self.max_sources_per_record
                    for idx in cand_indices
                ],
                dtype=torch.bool,
                device="cpu",
            )
            merge_mask = state_match & outcome_match & has_cap_mask
            has_conflicting_outcome = bool((state_match & (~outcome_match)).any().item())

            if bool(merge_mask.any().item()):
                combined = s_state + s_outcome
                matching_positions = torch.nonzero(merge_mask, as_tuple=False).flatten().tolist()
                best_pos = max(
                    matching_positions,
                    key=lambda pos: (float(combined[pos].item()), -cand_indices[pos]),
                )
                i_star = cand_indices[best_pos]

                self._append_source_provenance(
                    i_star,
                    episode_key=ep_key,
                    step_id=step_val,
                    starting_state_id=start_val,
                    obs_frame_id=obs_id,
                    next_obs_frame_id=next_obs_id,
                )
                self._seen_transitions[(ep_key, step_val)] = i_star

                self._merge_count_cpu[i_star] = int(self._merge_count_cpu[i_star].item()) + 1
                self._last_merged_step_cpu[i_star] = c_clk
                self._last_used_step_cpu[i_star] = c_clk
                self._last_used_step[i_star] = c_clk

                new_surp = max(float(self._surprise_cpu[i_star].item()), surp_val)
                self._surprise_cpu[i_star] = new_surp
                self._surprise[i_star] = new_surp

                old_err = float(self._pred_error_cpu[i_star].item())
                self._pred_error_cpu[i_star] = 0.5 * old_err + 0.5 * err_val
                self._salience_cpu[i_star] = max(
                    float(self._salience_cpu[i_star].item()), sal_val
                )
                self.logical_clock = c_clk
                return "merged"

        # Step 3: Admission gate.
        admit = (
            force_insert
            or (cur_size < 0.5 * self.capacity)
            or (surp_val >= self.tau_insert)
            or (rew_val != 0.0)
            or terminated
            or truncated
            or has_conflicting_outcome
            or (len(cand_indices) == 0)
        )
        if not admit:
            return "skipped_low_priority"

        # Step 4 & 5: Capacity handling, diversity reservation & eviction.
        if cur_size < self.capacity:
            slot = cur_size
            self._write_slot(
                slot,
                env_id=env_val,
                split_tag=split_tag,  # type: ignore[arg-type]
                episode_key=ep_key,
                step_id=step_val,
                starting_state_id=start_val,
                obs_frame_id=obs_id,
                next_obs_frame_id=next_obs_id,
                sk_cpu=sk_cpu,
                action_token=act_tok,
                action_repeat=act_rep,
                delta_cpu=delta_cpu,
                delta_key_cpu=delta_key_cpu,
                reward=rew_val,
                terminated=terminated,
                truncated=truncated,
                pred_error=err_val,
                surprise=surp_val,
                salience=sal_val,
                encoder_step=enc_step,
                hit_count=0,
                merge_count=0,
                last_used_step=c_clk,
                last_inserted_step=c_clk,
                last_merged_step=0,
                last_retrieved_step=0,
                is_append=True,
            )
            self._size = cur_size + 1
            self._seen_transitions[(ep_key, step_val)] = slot
            self.logical_clock = c_clk
            return "inserted"

        # Store at capacity: compute priorities & within-group redundancy.
        last_used_list = self._last_used_step_cpu[:cur_size].tolist()
        raw_ages = [max(0, c_clk - int(lu)) for lu in last_used_list]
        max_age = max(1, max(raw_ages, default=0))

        prios: list[float] = []
        for idx in range(cur_size):
            prios.append(
                self._compute_priority(
                    surprise=float(self._surprise_cpu[idx].item()),
                    hit_count=int(self._hit_count_cpu[idx].item()),
                    last_used_step=int(last_used_list[idx]),
                    reward=float(self._rewards_cpu[idx].item()),
                    terminated=bool(self._terminated_cpu[idx].item()),
                    c_clk=c_clk,
                    max_age=max_age,
                )
            )
        prio_in = self._compute_priority(
            surprise=surp_val,
            hit_count=0,
            last_used_step=c_clk,
            reward=rew_val,
            terminated=terminated,
            c_clk=c_clk,
            max_age=max_age,
        )

        # Diversity reservation count.
        n_div = min(math.floor(self.diversity_fraction * self.capacity), self.capacity - 1)
        groups: dict[tuple[str, str, int, int], list[int]] = {}
        for idx in range(cur_size):
            g_key = (
                self._env_ids[idx],
                self._split_tags[idx],
                int(self._action_tokens_cpu[idx].item()),
                int(self._action_repeats_cpu[idx].item()),
            )
            groups.setdefault(g_key, []).append(idx)

        redundancy = [-1.0] * cur_size
        for member_indices in groups.values():
            if len(member_indices) <= 1:
                continue
            idx_t = torch.tensor(member_indices, dtype=torch.long, device="cpu")
            keys_g = self._state_keys_cpu[idx_t]
            sim_mat = torch.clamp(torch.matmul(keys_g, keys_g.t()), -1.0, 1.0)
            sim_mat.fill_diagonal_(-2.0)
            max_sims = sim_mat.max(dim=1).values.tolist()
            for local_pos, slot_idx in enumerate(member_indices):
                redundancy[slot_idx] = float(max_sims[local_pos])

        ranked_for_div = sorted(
            range(cur_size),
            key=lambda idx: (redundancy[idx], -prios[idx], idx),
        )
        protected = set(ranked_for_div[:n_div])
        evictable = [idx for idx in range(cur_size) if idx not in protected]

        i_victim = min(
            evictable,
            key=lambda idx: (
                prios[idx],
                int(last_used_list[idx]),
                int(self._step_ids_cpu[idx].item()),
                idx,
            ),
        )

        if (not force_insert) and prio_in <= prios[i_victim]:
            return "skipped_low_priority"

        for old_ep, old_step in self._slot_source_transitions[i_victim]:
            self._seen_transitions.pop((old_ep, old_step), None)
        self.eviction_count += 1

        self._write_slot(
            i_victim,
            env_id=env_val,
            split_tag=split_tag,  # type: ignore[arg-type]
            episode_key=ep_key,
            step_id=step_val,
            starting_state_id=start_val,
            obs_frame_id=obs_id,
            next_obs_frame_id=next_obs_id,
            sk_cpu=sk_cpu,
            action_token=act_tok,
            action_repeat=act_rep,
            delta_cpu=delta_cpu,
            delta_key_cpu=delta_key_cpu,
            reward=rew_val,
            terminated=terminated,
            truncated=truncated,
            pred_error=err_val,
            surprise=surp_val,
            salience=sal_val,
            encoder_step=enc_step,
            hit_count=0,
            merge_count=0,
            last_used_step=c_clk,
            last_inserted_step=c_clk,
            last_merged_step=0,
            last_retrieved_step=0,
            is_append=False,
        )
        self._seen_transitions[(ep_key, step_val)] = i_victim
        self.logical_clock = c_clk
        return "inserted"

    @torch.no_grad()
    def record_hits(
        self,
        indices: torch.Tensor,
        *,
        current_step: int | None = None,
        allow_online_hit_updates: bool = False,
    ) -> None:
        """Increment retrieval ``hit_count`` (at most 1 per unique slot per batch) and advance ``logical_clock``."""
        if not isinstance(indices, torch.Tensor):
            raise TypeError(
                f"indices must be a torch.Tensor, got {type(indices).__name__}"
            )
        if current_step is not None:
            validate_int(current_step, "current_step", min_value=0)
        if not isinstance(allow_online_hit_updates, bool):
            raise TypeError(
                f"allow_online_hit_updates must be a bool, got {type(allow_online_hit_updates).__name__}"
            )
        flat = indices.detach().to(device="cpu").reshape(-1).tolist()
        valid_unique: list[int] = []
        seen: set[int] = set()
        for raw_idx in flat:
            idx = int(raw_idx)
            if idx < 0:
                continue
            if idx >= self._size:
                raise ValueError(
                    f"Retrieved memory index {idx} out of bounds for store size {self._size}"
                )
            if idx not in seen:
                if self._split_tags[idx] == "online" and not allow_online_hit_updates:
                    raise ValueError(
                        "Cannot update hit counters on 'online' records when allow_online_hit_updates=False"
                    )
                seen.add(idx)
                valid_unique.append(idx)

        if not valid_unique:
            return

        c_clk = self.logical_clock + 1
        for idx in valid_unique:
            self._hit_count_cpu[idx] = int(self._hit_count_cpu[idx].item()) + 1
            self._last_retrieved_step_cpu[idx] = c_clk
            self._last_used_step_cpu[idx] = c_clk
            self._last_used_step[idx] = c_clk
        self.logical_clock = c_clk

    @torch.no_grad()
    def clear_online_records(self) -> int:
        """Remove all ``split_tag == 'online'`` records cleanly without touching ``'train'`` records."""
        keep_indices = [
            idx for idx in range(self._size) if self._split_tags[idx] != "online"
        ]
        removed = self._size - len(keep_indices)
        if removed == 0:
            return 0

        new_size = len(keep_indices)
        if new_size > 0:
            keep_cpu = torch.tensor(keep_indices, dtype=torch.long, device="cpu")
            keep_dev = keep_cpu.to(self.device)

            self._state_keys[:new_size].copy_(self._state_keys[keep_dev])
            self._outcome_deltas[:new_size].copy_(self._outcome_deltas[keep_dev])
            self._action_tokens[:new_size].copy_(self._action_tokens[keep_dev])
            self._action_repeats[:new_size].copy_(self._action_repeats[keep_dev])
            self._surprise[:new_size].copy_(self._surprise[keep_dev])
            self._last_used_step[:new_size].copy_(self._last_used_step[keep_dev])
            self._step_ids[:new_size].copy_(self._step_ids[keep_dev])
            self._split_codes[:new_size].copy_(self._split_codes[keep_dev])
            self._env_codes[:new_size].copy_(self._env_codes[keep_dev])
            self._episode_codes[:new_size].copy_(self._episode_codes[keep_dev])
            self._start_state_codes[:new_size].copy_(self._start_state_codes[keep_dev])
            self._obs_frame_codes[:new_size].copy_(self._obs_frame_codes[keep_dev])
            self._next_obs_frame_codes[:new_size].copy_(
                self._next_obs_frame_codes[keep_dev]
            )

            self._state_keys_cpu[:new_size].copy_(self._state_keys_cpu[keep_cpu])
            self._outcome_delta_keys[:new_size].copy_(
                self._outcome_delta_keys[keep_cpu]
            )
            self._action_tokens_cpu[:new_size].copy_(self._action_tokens_cpu[keep_cpu])
            self._action_repeats_cpu[:new_size].copy_(
                self._action_repeats_cpu[keep_cpu]
            )
            self._step_ids_cpu[:new_size].copy_(self._step_ids_cpu[keep_cpu])
            self._encoder_step_cpu[:new_size].copy_(self._encoder_step_cpu[keep_cpu])
            self._hit_count_cpu[:new_size].copy_(self._hit_count_cpu[keep_cpu])
            self._merge_count_cpu[:new_size].copy_(self._merge_count_cpu[keep_cpu])
            self._last_used_step_cpu[:new_size].copy_(
                self._last_used_step_cpu[keep_cpu]
            )
            self._last_inserted_step_cpu[:new_size].copy_(
                self._last_inserted_step_cpu[keep_cpu]
            )
            self._last_merged_step_cpu[:new_size].copy_(
                self._last_merged_step_cpu[keep_cpu]
            )
            self._last_retrieved_step_cpu[:new_size].copy_(
                self._last_retrieved_step_cpu[keep_cpu]
            )
            self._rewards_cpu[:new_size].copy_(self._rewards_cpu[keep_cpu])
            self._pred_error_cpu[:new_size].copy_(self._pred_error_cpu[keep_cpu])
            self._surprise_cpu[:new_size].copy_(self._surprise_cpu[keep_cpu])
            self._salience_cpu[:new_size].copy_(self._salience_cpu[keep_cpu])
            self._terminated_cpu[:new_size].copy_(self._terminated_cpu[keep_cpu])
            self._truncated_cpu[:new_size].copy_(self._truncated_cpu[keep_cpu])
            self._source_episode_codes[:new_size].copy_(
                self._source_episode_codes[keep_dev]
            )
            self._source_step_ids[:new_size].copy_(self._source_step_ids[keep_dev])
            self._source_start_state_codes[:new_size].copy_(
                self._source_start_state_codes[keep_dev]
            )
            self._source_obs_frame_codes[:new_size].copy_(
                self._source_obs_frame_codes[keep_dev]
            )
            self._source_next_obs_frame_codes[:new_size].copy_(
                self._source_next_obs_frame_codes[keep_dev]
            )
            self._source_counts[:new_size].copy_(self._source_counts[keep_dev])

        if new_size < self.capacity:
            self._source_episode_codes[new_size:].fill_(-1)
            self._source_step_ids[new_size:].fill_(-1)
            self._source_start_state_codes[new_size:].fill_(-1)
            self._source_obs_frame_codes[new_size:].fill_(-1)
            self._source_next_obs_frame_codes[new_size:].fill_(-1)
            self._source_counts[new_size:].zero_()

        self._env_ids = [self._env_ids[i] for i in keep_indices]
        self._split_tags = [self._split_tags[i] for i in keep_indices]
        self._episode_keys = [self._episode_keys[i] for i in keep_indices]
        self._starting_state_ids = [self._starting_state_ids[i] for i in keep_indices]
        self._obs_frame_ids = [self._obs_frame_ids[i] for i in keep_indices]
        self._next_obs_frame_ids = [self._next_obs_frame_ids[i] for i in keep_indices]
        self._slot_source_transitions = [
            self._slot_source_transitions[i] for i in keep_indices
        ]
        self._slot_source_starting_state_ids = [
            self._slot_source_starting_state_ids[i] for i in keep_indices
        ]
        self._slot_source_obs_frame_ids = [
            self._slot_source_obs_frame_ids[i] for i in keep_indices
        ]
        self._slot_source_next_obs_frame_ids = [
            self._slot_source_next_obs_frame_ids[i] for i in keep_indices
        ]

        self._size = new_size
        self._seen_transitions = {}
        for i in range(new_size):
            for src_ep, src_step in self._slot_source_transitions[i]:
                self._seen_transitions[(src_ep, src_step)] = i
        return removed

    def get_record(
        self,
        idx: int,
        *,
        device: torch.device | str = "cpu",
    ) -> EpisodicMemoryRecord:
        """Materialize slot ``idx`` as an immutable ``EpisodicMemoryRecord`` on ``device`` (R3)."""
        slot = validate_int(idx, "idx", min_value=0, max_value=max(self._size - 1, -1))
        if self._size == 0 or slot >= self._size:
            raise IndexError(f"Record index {idx} out of range for store size {self._size}")
        target_device = canonical_device(device)
        return EpisodicMemoryRecord(
            memory_idx=slot,
            env_id=self._env_ids[slot],
            split_tag=self._split_tags[slot],
            episode_key=self._episode_keys[slot],
            step_id=int(self._step_ids_cpu[slot].item()),
            starting_state_id=self._starting_state_ids[slot],
            obs_frame_id=self._obs_frame_ids[slot],
            next_obs_frame_id=self._next_obs_frame_ids[slot],
            state_key=self._state_keys_cpu[slot].to(device=target_device).clone(),
            action_token=int(self._action_tokens_cpu[slot].item()),
            action_repeat=int(self._action_repeats_cpu[slot].item()),
            outcome_delta_compact=self._outcome_deltas[slot]
            .detach()
            .to(device=target_device)
            .clone(),
            outcome_delta_key=self._outcome_delta_keys[slot]
            .to(device=target_device)
            .clone(),
            reward=float(self._rewards_cpu[slot].item()),
            terminated=bool(self._terminated_cpu[slot].item()),
            truncated=bool(self._truncated_cpu[slot].item()),
            pred_error=float(self._pred_error_cpu[slot].item()),
            surprise=float(self._surprise_cpu[slot].item()),
            salience=float(self._salience_cpu[slot].item()),
            encoder_step=int(self._encoder_step_cpu[slot].item()),
            hit_count=int(self._hit_count_cpu[slot].item()),
            merge_count=int(self._merge_count_cpu[slot].item()),
            last_used_step=int(self._last_used_step_cpu[slot].item()),
            last_inserted_step=int(self._last_inserted_step_cpu[slot].item()),
            last_merged_step=int(self._last_merged_step_cpu[slot].item()),
            last_retrieved_step=int(self._last_retrieved_step_cpu[slot].item()),
            source_transitions=tuple(self._slot_source_transitions[slot]),
            source_starting_state_ids=tuple(self._slot_source_starting_state_ids[slot]),
            source_obs_frame_ids=tuple(self._slot_source_obs_frame_ids[slot]),
            source_next_obs_frame_ids=tuple(self._slot_source_next_obs_frame_ids[slot]),
        )

    def fingerprint(self) -> str:
        """Return a deterministic SHA-256 digest of config, counters, tensors, and provenance."""
        hasher = hashlib.sha256()
        meta = (
            f"v={_STORE_VERSION}|cap={self.capacity}|d={self.latent_dim}|"
            f"gk={self.key_grid_size}|gv={self.value_grid_size}|na={self.num_actions}|"
            f"splits={self.allowed_splits}|online={self.allow_online_records}|"
            f"tau=({self.tau_dedup},{self.tau_outcome_dedup},{self.tau_insert})|"
            f"div={self.diversity_fraction}|ew={self.eviction_weights}|"
            f"msrc={self.max_sources_per_record}|"
            f"seed={self.seed}|size={self._size}|clk={self.logical_clock}"
        )
        hasher.update(meta.encode("utf-8"))
        n = self._size
        if n > 0:
            for tensor in (
                self._state_keys_cpu[:n],
                self._outcome_deltas[:n].detach().to(device="cpu"),
                self._outcome_delta_keys[:n],
                self._action_tokens_cpu[:n],
                self._action_repeats_cpu[:n],
                self._step_ids_cpu[:n],
                self._encoder_step_cpu[:n],
                self._hit_count_cpu[:n],
                self._merge_count_cpu[:n],
                self._last_used_step_cpu[:n],
                self._last_inserted_step_cpu[:n],
                self._last_merged_step_cpu[:n],
                self._last_retrieved_step_cpu[:n],
                self._rewards_cpu[:n],
                self._pred_error_cpu[:n],
                self._surprise_cpu[:n],
                self._salience_cpu[:n],
                self._terminated_cpu[:n],
                self._truncated_cpu[:n],
            ):
                hasher.update(np.ascontiguousarray(tensor.numpy()).tobytes())
            for item in (
                self._env_ids,
                self._split_tags,
                self._episode_keys,
                self._starting_state_ids,
                self._obs_frame_ids,
                self._next_obs_frame_ids,
                tuple(tuple(x) for x in self._slot_source_transitions),
                tuple(tuple(x) for x in self._slot_source_starting_state_ids),
                tuple(tuple(x) for x in self._slot_source_obs_frame_ids),
                tuple(tuple(x) for x in self._slot_source_next_obs_frame_ids),
            ):
                hasher.update(repr(tuple(item)).encode("utf-8"))
        return hasher.hexdigest()

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Atomically persist store snapshot on CPU using temp file + fsync + ``os.replace``."""
        if not isinstance(overwrite, bool):
            raise TypeError(
                f"overwrite must be a bool, got {type(overwrite).__name__}"
            )
        target = Path(path)
        if target.exists() and not overwrite:
            raise FileExistsError(
                f"EpisodicMemoryStore file already exists at {target} (pass overwrite=True to replace)"
            )
        target.parent.mkdir(parents=True, exist_ok=True)

        n = self._size
        payload: dict[str, Any] = {
            "store_version": _STORE_VERSION,
            "size": n,
            "logical_clock": self.logical_clock,
            "config": {
                "capacity": self.capacity,
                "latent_dim": self.latent_dim,
                "key_grid_size": self.key_grid_size,
                "value_grid_size": self.value_grid_size,
                "num_actions": self.num_actions,
                "allowed_splits": self.allowed_splits,
                "allow_online_records": self.allow_online_records,
                "tau_dedup": self.tau_dedup,
                "tau_outcome_dedup": self.tau_outcome_dedup,
                "tau_insert": self.tau_insert,
                "diversity_fraction": self.diversity_fraction,
                "eviction_weights": self.eviction_weights,
                "max_sources_per_record": self.max_sources_per_record,
                "seed": self.seed,
            },
            "tensors": {
                "state_keys": self._state_keys_cpu[:n].clone(),
                "outcome_deltas": self._outcome_deltas[:n].detach().to("cpu").clone(),
                "outcome_delta_keys": self._outcome_delta_keys[:n].clone(),
                "action_tokens": self._action_tokens_cpu[:n].clone(),
                "action_repeats": self._action_repeats_cpu[:n].clone(),
                "step_ids": self._step_ids_cpu[:n].clone(),
                "encoder_step": self._encoder_step_cpu[:n].clone(),
                "hit_count": self._hit_count_cpu[:n].clone(),
                "merge_count": self._merge_count_cpu[:n].clone(),
                "last_used_step": self._last_used_step_cpu[:n].clone(),
                "last_inserted_step": self._last_inserted_step_cpu[:n].clone(),
                "last_merged_step": self._last_merged_step_cpu[:n].clone(),
                "last_retrieved_step": self._last_retrieved_step_cpu[:n].clone(),
                "rewards": self._rewards_cpu[:n].clone(),
                "pred_error": self._pred_error_cpu[:n].clone(),
                "surprise": self._surprise_cpu[:n].clone(),
                "salience": self._salience_cpu[:n].clone(),
                "terminated": self._terminated_cpu[:n].clone(),
                "truncated": self._truncated_cpu[:n].clone(),
            },
            "provenance": {
                "env_ids": tuple(self._env_ids),
                "split_tags": tuple(self._split_tags),
                "episode_keys": tuple(self._episode_keys),
                "starting_state_ids": tuple(self._starting_state_ids),
                "obs_frame_ids": tuple(self._obs_frame_ids),
                "next_obs_frame_ids": tuple(self._next_obs_frame_ids),
                "source_transitions": tuple(
                    tuple(x) for x in self._slot_source_transitions
                ),
                "source_starting_state_ids": tuple(
                    tuple(x) for x in self._slot_source_starting_state_ids
                ),
                "source_obs_frame_ids": tuple(
                    tuple(x) for x in self._slot_source_obs_frame_ids
                ),
                "source_next_obs_frame_ids": tuple(
                    tuple(x) for x in self._slot_source_next_obs_frame_ids
                ),
            },
        }

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                torch.save(payload, tmp_file)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        return target.resolve()

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
        allowed_splits: tuple[Literal["train", "online"], ...] | None = None,
        allow_online_records: bool | None = None,
    ) -> EpisodicMemoryStore:
        """Load and validate an ``EpisodicMemoryStore`` snapshot onto ``map_location``."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"EpisodicMemoryStore file not found: {src}")

        payload = torch.load(src, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError("Invalid EpisodicMemoryStore payload: expected dict")

        required_top = {"store_version", "size", "logical_clock", "config", "tensors", "provenance"}
        actual_top = set(payload.keys())
        missing_top = required_top - actual_top
        if missing_top:
            raise ValueError(
                f"EpisodicMemoryStore payload missing required keys: {sorted(missing_top)}"
            )
        extra_top = actual_top - required_top
        if extra_top:
            raise ValueError(
                f"EpisodicMemoryStore payload contains unexpected keys: {sorted(extra_top)}"
            )
        if payload["store_version"] != _STORE_VERSION:
            raise ValueError(
                f"Unsupported store_version {payload['store_version']!r}, expected {_STORE_VERSION}"
            )

        cfg = payload["config"]
        if not isinstance(cfg, dict):
            raise ValueError("EpisodicMemoryStore config must be a dict")
        required_cfg = {
            "capacity",
            "latent_dim",
            "key_grid_size",
            "value_grid_size",
            "num_actions",
            "allowed_splits",
            "tau_dedup",
            "tau_outcome_dedup",
            "tau_insert",
            "diversity_fraction",
            "eviction_weights",
            "max_sources_per_record",
            "seed",
        }
        missing_cfg = required_cfg - set(cfg.keys())
        if missing_cfg:
            raise ValueError(
                f"EpisodicMemoryStore config missing keys: {sorted(missing_cfg)}"
            )

        eff_splits = (
            _validate_allowed_splits(allowed_splits)
            if allowed_splits is not None
            else _validate_allowed_splits(cfg["allowed_splits"])
        )
        eff_online = (
            allow_online_records
            if allow_online_records is not None
            else bool(cfg.get("allow_online_records", False))
        )
        if not isinstance(eff_online, bool):
            raise TypeError("allow_online_records must be a bool")

        store = cls(
            capacity=cfg["capacity"],
            latent_dim=cfg["latent_dim"],
            key_grid_size=cfg["key_grid_size"],
            value_grid_size=cfg["value_grid_size"],
            num_actions=cfg["num_actions"],
            allowed_splits=eff_splits,
            allow_online_records=eff_online,
            tau_dedup=cfg["tau_dedup"],
            tau_outcome_dedup=cfg["tau_outcome_dedup"],
            tau_insert=cfg["tau_insert"],
            diversity_fraction=cfg["diversity_fraction"],
            eviction_weights=cfg["eviction_weights"],
            max_sources_per_record=cfg["max_sources_per_record"],
            seed=cfg["seed"],
            device=map_location,
        )

        size = validate_int(
            payload["size"], "size", min_value=0, max_value=store.capacity
        )
        store.logical_clock = validate_int(
            payload["logical_clock"], "logical_clock", min_value=0
        )

        tensors = payload["tensors"]
        prov = payload["provenance"]
        if not isinstance(tensors, dict) or not isinstance(prov, dict):
            raise ValueError("tensors and provenance must be dicts")

        expected_tensors: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {
            "state_keys": (torch.float32, (size, store.key_dim)),
            "outcome_deltas": (
                torch.float32,
                (size, store.value_num_tokens, store.latent_dim),
            ),
            "outcome_delta_keys": (torch.float32, (size, store._outcome_key_dim)),
            "action_tokens": (torch.int64, (size,)),
            "action_repeats": (torch.int64, (size,)),
            "step_ids": (torch.int64, (size,)),
            "encoder_step": (torch.int64, (size,)),
            "hit_count": (torch.int64, (size,)),
            "merge_count": (torch.int64, (size,)),
            "last_used_step": (torch.int64, (size,)),
            "last_inserted_step": (torch.int64, (size,)),
            "last_merged_step": (torch.int64, (size,)),
            "last_retrieved_step": (torch.int64, (size,)),
            "rewards": (torch.float32, (size,)),
            "pred_error": (torch.float32, (size,)),
            "surprise": (torch.float32, (size,)),
            "salience": (torch.float32, (size,)),
            "terminated": (torch.bool, (size,)),
            "truncated": (torch.bool, (size,)),
        }
        missing_t = set(expected_tensors.keys()) - set(tensors.keys())
        if missing_t:
            raise ValueError(f"Missing tensor keys in store: {sorted(missing_t)}")
        for name, (exp_dtype, exp_shape) in expected_tensors.items():
            t = tensors[name]
            if not isinstance(t, torch.Tensor):
                raise ValueError(f"Tensor field {name!r} is not a torch.Tensor")
            if t.dtype != exp_dtype:
                raise ValueError(
                    f"Tensor {name!r} dtype {t.dtype} != expected {exp_dtype}"
                )
            if tuple(t.shape) != exp_shape:
                raise ValueError(
                    f"Tensor {name!r} shape {tuple(t.shape)} != expected {exp_shape}"
                )
            if t.is_floating_point() and size > 0 and not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Tensor {name!r} contains NaN or Inf")

        expected_prov = (
            "env_ids",
            "split_tags",
            "episode_keys",
            "starting_state_ids",
            "obs_frame_ids",
            "next_obs_frame_ids",
            "source_transitions",
            "source_starting_state_ids",
            "source_obs_frame_ids",
            "source_next_obs_frame_ids",
        )
        missing_p = set(expected_prov) - set(prov.keys())
        if missing_p:
            raise ValueError(f"Missing provenance keys in store: {sorted(missing_p)}")
        for name in expected_prov:
            seq = prov[name]
            if not isinstance(seq, (tuple, list)) or len(seq) != size:
                raise ValueError(
                    f"Provenance {name!r} must be sequence of length {size}"
                )

        if size == 0:
            return store

        env_ids = [validate_non_empty_str(x, f"env_ids[{i}]") for i, x in enumerate(prov["env_ids"])]
        split_tags: list[Literal["train", "online"]] = []
        for i, st in enumerate(prov["split_tags"]):
            if not isinstance(st, str) or st not in _ALLOWED_STORE_SPLITS:
                raise ValueError(
                    f"Loaded split_tags[{i}]={st!r} must be in {_ALLOWED_STORE_SPLITS}"
                )
            if st not in eff_splits:
                raise ValueError(
                    f"Loaded split_tags[{i}]={st!r} not in allowed_splits={eff_splits}"
                )
            split_tags.append(st)  # type: ignore[arg-type]

        episode_keys: list[EpisodeKey] = []
        step_list = tensors["step_ids"].tolist()
        for i, raw_ep in enumerate(prov["episode_keys"]):
            ep_key = validate_episode_key(raw_ep, f"episode_keys[{i}]")
            if ep_key[0] != env_ids[i]:
                raise ValueError(
                    f"episode_keys[{i}][0] ({ep_key[0]!r}) != env_ids[{i}] ({env_ids[i]!r})"
                )
            sid = int(step_list[i])
            if sid < 0:
                raise ValueError(f"step_ids[{i}] must be >= 0, got {sid}")
            episode_keys.append(ep_key)

        start_ids = [
            validate_optional_non_empty_str(x, f"starting_state_ids[{i}]")
            for i, x in enumerate(prov["starting_state_ids"])
        ]
        obs_ids = [
            validate_non_empty_str(x, f"obs_frame_ids[{i}]")
            for i, x in enumerate(prov["obs_frame_ids"])
        ]
        next_obs_ids = [
            validate_non_empty_str(x, f"next_obs_frame_ids[{i}]")
            for i, x in enumerate(prov["next_obs_frame_ids"])
        ]

        seen: dict[tuple[EpisodeKey, int], int] = {}
        slot_src_trans: list[list[tuple[EpisodeKey, int]]] = []
        slot_src_starts: list[list[str | None]] = []
        slot_src_obs: list[list[str]] = []
        slot_src_next_obs: list[list[str]] = []
        for i in range(size):
            raw_st = prov["source_transitions"][i]
            raw_ss = prov["source_starting_state_ids"][i]
            raw_so = prov["source_obs_frame_ids"][i]
            raw_sn = prov["source_next_obs_frame_ids"][i]
            if (
                not isinstance(raw_st, (tuple, list))
                or not isinstance(raw_ss, (tuple, list))
                or not isinstance(raw_so, (tuple, list))
                or not isinstance(raw_sn, (tuple, list))
            ):
                raise ValueError(f"Slot {i} source provenance fields must be sequences")
            n_src = len(raw_st)
            if n_src < 1 or n_src > store.max_sources_per_record:
                raise ValueError(
                    f"Slot {i} source count {n_src} outside [1, {store.max_sources_per_record}]"
                )
            if len(raw_ss) != n_src or len(raw_so) != n_src or len(raw_sn) != n_src:
                raise ValueError(f"Slot {i} source provenance length mismatch")

            s_trans_i: list[tuple[EpisodeKey, int]] = []
            s_starts_i: list[str | None] = []
            s_obs_i: list[str] = []
            s_next_i: list[str] = []
            for j in range(n_src):
                pair = raw_st[j]
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError(f"Invalid source_transitions[{i}][{j}]: {pair!r}")
                s_ep = validate_episode_key(pair[0], f"source_transitions[{i}][{j}][0]")
                if s_ep[0] != env_ids[i]:
                    raise ValueError(
                        f"source_transitions[{i}][{j}] env ({s_ep[0]!r}) != env_ids[{i}] ({env_ids[i]!r})"
                    )
                s_step = validate_int(pair[1], f"source_transitions[{i}][{j}][1]", min_value=0)
                if (s_ep, s_step) in seen:
                    raise ValueError(
                        f"Duplicate source (episode_key={s_ep}, step_id={s_step}) in loaded store"
                    )
                seen[(s_ep, s_step)] = i
                s_trans_i.append((s_ep, s_step))
                s_starts_i.append(
                    validate_optional_non_empty_str(
                        raw_ss[j], f"source_starting_state_ids[{i}][{j}]"
                    )
                )
                s_obs_i.append(
                    validate_non_empty_str(raw_so[j], f"source_obs_frame_ids[{i}][{j}]")
                )
                s_next_i.append(
                    validate_non_empty_str(
                        raw_sn[j], f"source_next_obs_frame_ids[{i}][{j}]"
                    )
                )

            if s_trans_i[0] != (episode_keys[i], int(step_list[i])):
                raise ValueError(
                    f"Slot {i} canonical identity does not match source_transitions[{i}][0]"
                )
            slot_src_trans.append(s_trans_i)
            slot_src_starts.append(s_starts_i)
            slot_src_obs.append(s_obs_i)
            slot_src_next_obs.append(s_next_i)

        if bool(((tensors["action_tokens"] < 0) | (tensors["action_tokens"] >= store.num_actions)).any().item()):
            raise ValueError("Loaded action_tokens out of valid range")
        if bool((tensors["action_repeats"] < 1).any().item()):
            raise ValueError("Loaded action_repeats must be >= 1")
        if bool((tensors["pred_error"] < 0.0).any().item()) or bool((tensors["salience"] < 0.0).any().item()):
            raise ValueError("Loaded pred_error and salience must be >= 0.0")

        store._size = size
        store._seen_transitions = seen
        store._env_ids = env_ids
        store._split_tags = split_tags
        store._episode_keys = episode_keys
        store._starting_state_ids = start_ids
        store._obs_frame_ids = obs_ids
        store._next_obs_frame_ids = next_obs_ids
        store._slot_source_transitions = slot_src_trans
        store._slot_source_starting_state_ids = slot_src_starts
        store._slot_source_obs_frame_ids = slot_src_obs
        store._slot_source_next_obs_frame_ids = slot_src_next_obs

        # Populate CPU canonical arrays.
        store._state_keys_cpu[:size].copy_(tensors["state_keys"])
        store._outcome_delta_keys[:size].copy_(tensors["outcome_delta_keys"])
        store._action_tokens_cpu[:size].copy_(tensors["action_tokens"])
        store._action_repeats_cpu[:size].copy_(tensors["action_repeats"])
        store._step_ids_cpu[:size].copy_(tensors["step_ids"])
        store._encoder_step_cpu[:size].copy_(tensors["encoder_step"])
        store._hit_count_cpu[:size].copy_(tensors["hit_count"])
        store._merge_count_cpu[:size].copy_(tensors["merge_count"])
        store._last_used_step_cpu[:size].copy_(tensors["last_used_step"])
        store._last_inserted_step_cpu[:size].copy_(tensors["last_inserted_step"])
        store._last_merged_step_cpu[:size].copy_(tensors["last_merged_step"])
        store._last_retrieved_step_cpu[:size].copy_(tensors["last_retrieved_step"])
        store._rewards_cpu[:size].copy_(tensors["rewards"])
        store._pred_error_cpu[:size].copy_(tensors["pred_error"])
        store._surprise_cpu[:size].copy_(tensors["surprise"])
        store._salience_cpu[:size].copy_(tensors["salience"])
        store._terminated_cpu[:size].copy_(tensors["terminated"])
        store._truncated_cpu[:size].copy_(tensors["truncated"])

        # Populate hot retrieval tensors on map_location.
        store._state_keys[:size].copy_(tensors["state_keys"].to(store.device))
        store._outcome_deltas[:size].copy_(tensors["outcome_deltas"].to(store.device))
        store._action_tokens[:size].copy_(tensors["action_tokens"].to(store.device))
        store._action_repeats[:size].copy_(tensors["action_repeats"].to(store.device))
        store._surprise[:size].copy_(tensors["surprise"].to(store.device))
        store._last_used_step[:size].copy_(tensors["last_used_step"].to(store.device))
        store._step_ids[:size].copy_(tensors["step_ids"].to(store.device))

        # Rebuild intern codes cleanly.
        split_codes = [0 if st == "train" else 1 for st in split_tags]
        env_codes = [store._env_intern.get_or_add(e) for e in env_ids]
        ep_codes = [store._episode_intern.get_or_add(ep) for ep in episode_keys]
        start_codes = [
            -1 if s is None else store._start_state_intern.get_or_add(s)
            for s in start_ids
        ]
        obs_codes = [store._frame_intern.get_or_add(f) for f in obs_ids]
        next_obs_codes = [store._frame_intern.get_or_add(f) for f in next_obs_ids]

        store._split_codes[:size].copy_(
            torch.tensor(split_codes, dtype=torch.int64, device=store.device)
        )
        store._env_codes[:size].copy_(
            torch.tensor(env_codes, dtype=torch.int64, device=store.device)
        )
        store._episode_codes[:size].copy_(
            torch.tensor(ep_codes, dtype=torch.int64, device=store.device)
        )
        store._start_state_codes[:size].copy_(
            torch.tensor(start_codes, dtype=torch.int64, device=store.device)
        )
        store._obs_frame_codes[:size].copy_(
            torch.tensor(obs_codes, dtype=torch.int64, device=store.device)
        )
        store._next_obs_frame_codes[:size].copy_(
            torch.tensor(next_obs_codes, dtype=torch.int64, device=store.device)
        )

        src_ep_mat = torch.full(
            (size, store.max_sources_per_record), -1, dtype=torch.int64, device="cpu"
        )
        src_step_mat = torch.full(
            (size, store.max_sources_per_record), -1, dtype=torch.int64, device="cpu"
        )
        src_start_mat = torch.full(
            (size, store.max_sources_per_record), -1, dtype=torch.int64, device="cpu"
        )
        src_obs_mat = torch.full(
            (size, store.max_sources_per_record), -1, dtype=torch.int64, device="cpu"
        )
        src_next_mat = torch.full(
            (size, store.max_sources_per_record), -1, dtype=torch.int64, device="cpu"
        )
        src_cnt_vec = torch.zeros((size,), dtype=torch.int64, device="cpu")
        for i in range(size):
            n_src = len(slot_src_trans[i])
            src_cnt_vec[i] = n_src
            for j in range(n_src):
                s_ep, s_step = slot_src_trans[i][j]
                s_start = slot_src_starts[i][j]
                src_ep_mat[i, j] = store._episode_intern.get_or_add(s_ep)
                src_step_mat[i, j] = s_step
                src_start_mat[i, j] = (
                    -1 if s_start is None else store._start_state_intern.get_or_add(s_start)
                )
                src_obs_mat[i, j] = store._frame_intern.get_or_add(slot_src_obs[i][j])
                src_next_mat[i, j] = store._frame_intern.get_or_add(
                    slot_src_next_obs[i][j]
                )
        store._source_episode_codes[:size].copy_(src_ep_mat.to(store.device))
        store._source_step_ids[:size].copy_(src_step_mat.to(store.device))
        store._source_start_state_codes[:size].copy_(src_start_mat.to(store.device))
        store._source_obs_frame_codes[:size].copy_(src_obs_mat.to(store.device))
        store._source_next_obs_frame_codes[:size].copy_(src_next_mat.to(store.device))
        store._source_counts[:size].copy_(src_cnt_vec.to(store.device))
        return store
