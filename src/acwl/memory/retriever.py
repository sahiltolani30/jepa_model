"""Leakage-isolated episodic memory retrieval and conditioning batch containers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from acwl.memory.episodic import EpisodicMemoryStore
from acwl.memory.ops import (
    EpisodeKey,
    canonical_device,
    safe_masked_softmax,
    validate_episode_key,
    validate_finite_float,
    validate_int,
    validate_non_empty_str,
    validate_optional_non_empty_str,
)

_ALLOWED_QUERY_SPLITS = ("train", "val", "test", "online")


@dataclass(frozen=True)
class RetrievedMemoryBatch:
    """Non-differentiable conditioning payload returned by ``MemoryRetriever.query_step``."""

    outcome_deltas: torch.Tensor
    weights: torch.Tensor
    valid_mask: torch.Tensor
    max_similarity: torch.Tensor
    mean_surprise: torch.Tensor
    retrieved_indices: torch.Tensor

    def __post_init__(self) -> None:
        tensor_specs = (
            ("outcome_deltas", self.outcome_deltas, torch.float32, 4),
            ("weights", self.weights, torch.float32, 2),
            ("valid_mask", self.valid_mask, torch.bool, 2),
            ("max_similarity", self.max_similarity, torch.float32, 1),
            ("mean_surprise", self.mean_surprise, torch.float32, 1),
            ("retrieved_indices", self.retrieved_indices, torch.int64, 2),
        )
        for name, tensor, exp_dtype, exp_ndim in tensor_specs:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
                )
            if tensor.dtype != exp_dtype:
                raise TypeError(
                    f"{name} must have dtype {exp_dtype}, got {tensor.dtype}"
                )
            if tensor.is_floating_point() and tensor.requires_grad:
                raise ValueError(f"{name} must have requires_grad == False")
            if tensor.ndim != exp_ndim or any(d <= 0 for d in tensor.shape):
                raise ValueError(
                    f"{name} must have positive rank-{exp_ndim} shape, got {tuple(tensor.shape)}"
                )
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"{name} contains NaN or Inf")

        batch_size, top_m, num_mem, latent_dim = self.outcome_deltas.shape
        device = self.outcome_deltas.device
        for name, tensor, _, _ in tensor_specs[1:]:
            if tensor.device != device:
                raise ValueError(
                    f"{name} device ({tensor.device}) must match outcome_deltas device ({device})"
                )

        if self.weights.shape != (batch_size, top_m):
            raise ValueError(
                f"weights shape {tuple(self.weights.shape)} != {(batch_size, top_m)}"
            )
        if self.valid_mask.shape != (batch_size, top_m):
            raise ValueError(
                f"valid_mask shape {tuple(self.valid_mask.shape)} != {(batch_size, top_m)}"
            )
        if self.max_similarity.shape != (batch_size,):
            raise ValueError(
                f"max_similarity shape {tuple(self.max_similarity.shape)} != {(batch_size,)}"
            )
        if self.mean_surprise.shape != (batch_size,):
            raise ValueError(
                f"mean_surprise shape {tuple(self.mean_surprise.shape)} != {(batch_size,)}"
            )
        if self.retrieved_indices.shape != (batch_size, top_m):
            raise ValueError(
                f"retrieved_indices shape {tuple(self.retrieved_indices.shape)} != {(batch_size, top_m)}"
            )

        if bool((self.weights < 0.0).any().item()):
            raise ValueError("weights must be non-negative")
        invalid = ~self.valid_mask
        if bool(invalid.any().item()):
            if bool((self.weights[invalid] != 0.0).any().item()):
                raise ValueError("weights must be exact 0.0 on invalid slots")
            if bool((self.retrieved_indices[invalid] != -1).any().item()):
                raise ValueError("retrieved_indices must be exact -1 on invalid slots")
        if bool(self.valid_mask.any().item()):
            if bool((self.retrieved_indices[self.valid_mask] < 0).any().item()):
                raise ValueError("retrieved_indices must be >= 0 on valid slots")

        row_has_mem = self.valid_mask.any(dim=-1)
        if bool(row_has_mem.any().item()):
            weight_sums = self.weights.sum(dim=-1)[row_has_mem]
            if not bool(
                torch.allclose(
                    weight_sums,
                    torch.ones_like(weight_sums),
                    atol=1e-4,
                    rtol=1e-4,
                )
            ):
                raise ValueError("weights on valid rows must sum to 1.0 +- 1e-4")
            valid_sims = self.max_similarity[row_has_mem]
            if bool(((valid_sims < -1.0 - 1e-5) | (valid_sims > 1.0 + 1e-5)).any().item()):
                raise ValueError("max_similarity on valid rows must lie in [-1.0, 1.0]")
        no_mem = ~row_has_mem
        if bool(no_mem.any().item()):
            if bool((self.max_similarity[no_mem] != 0.0).any().item()):
                raise ValueError("max_similarity must be exact 0.0 on all-invalid rows")
            if bool((self.mean_surprise[no_mem] != 0.0).any().item()):
                raise ValueError("mean_surprise must be exact 0.0 on all-invalid rows")

    @classmethod
    def empty(
        cls,
        batch_size: int,
        top_m: int,
        num_mem_tokens: int,
        latent_dim: int,
        *,
        device: torch.device | str = "cpu",
    ) -> RetrievedMemoryBatch:
        """Create an all-invalid ``RetrievedMemoryBatch`` with exact zeroed weights and ``-1`` indices."""
        bsz = validate_int(batch_size, "batch_size", min_value=1)
        m = validate_int(top_m, "top_m", min_value=1)
        n_mem = validate_int(num_mem_tokens, "num_mem_tokens", min_value=1)
        d = validate_int(latent_dim, "latent_dim", min_value=1)
        dev = canonical_device(device)
        return cls(
            outcome_deltas=torch.zeros(
                (bsz, m, n_mem, d), dtype=torch.float32, device=dev
            ),
            weights=torch.zeros((bsz, m), dtype=torch.float32, device=dev),
            valid_mask=torch.zeros((bsz, m), dtype=torch.bool, device=dev),
            max_similarity=torch.zeros((bsz,), dtype=torch.float32, device=dev),
            mean_surprise=torch.zeros((bsz,), dtype=torch.float32, device=dev),
            retrieved_indices=torch.full((bsz, m), -1, dtype=torch.int64, device=dev),
        )

    def to(self, device: torch.device | str) -> RetrievedMemoryBatch:
        """Move all payload tensors to ``device`` and return a new ``RetrievedMemoryBatch``."""
        target = canonical_device(device)
        if target == self.outcome_deltas.device:
            return self
        return RetrievedMemoryBatch(
            outcome_deltas=self.outcome_deltas.to(target),
            weights=self.weights.to(target),
            valid_mask=self.valid_mask.to(target),
            max_similarity=self.max_similarity.to(target),
            mean_surprise=self.mean_surprise.to(target),
            retrieved_indices=self.retrieved_indices.to(target),
        )


@dataclass(frozen=True)
class MemoryQueryMetadata:
    """Per-batch provenance required for R3/R4/R6 split, causal, sibling, and clone isolation."""

    env_ids: tuple[str, ...]
    split_tag: Literal["train", "val", "test", "online"]
    episode_keys: tuple[EpisodeKey, ...]
    anchor_steps: torch.Tensor
    starting_state_ids: tuple[str | None, ...]
    query_frame_ids: tuple[str, ...]
    target_frame_ids: tuple[str, ...] | None = None
    exclude_exact_clones: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.split_tag, str):
            raise TypeError(
                f"split_tag must be a str, got {type(self.split_tag).__name__}"
            )
        if self.split_tag not in _ALLOWED_QUERY_SPLITS:
            raise ValueError(
                f"split_tag must be one of {_ALLOWED_QUERY_SPLITS}, got {self.split_tag!r}"
            )
        if not isinstance(self.exclude_exact_clones, bool):
            raise TypeError(
                f"exclude_exact_clones must be a bool, got {type(self.exclude_exact_clones).__name__}"
            )
        if not isinstance(self.env_ids, tuple) or len(self.env_ids) == 0:
            raise ValueError("env_ids must be a non-empty tuple[str, ...]")
        batch_size = len(self.env_ids)
        for i, env_id in enumerate(self.env_ids):
            validate_non_empty_str(env_id, f"env_ids[{i}]")

        if not isinstance(self.episode_keys, tuple) or len(self.episode_keys) != batch_size:
            raise ValueError(
                f"episode_keys must be a tuple of length {batch_size}"
            )
        validated_eps: list[EpisodeKey] = []
        for i, raw_ep in enumerate(self.episode_keys):
            ep = validate_episode_key(raw_ep, f"episode_keys[{i}]")
            if ep[0] != self.env_ids[i]:
                raise ValueError(
                    f"episode_keys[{i}][0] ({ep[0]!r}) must match env_ids[{i}] ({self.env_ids[i]!r})"
                )
            validated_eps.append(ep)
        object.__setattr__(self, "episode_keys", tuple(validated_eps))

        if not isinstance(self.anchor_steps, torch.Tensor):
            raise TypeError(
                f"anchor_steps must be a torch.Tensor, got {type(self.anchor_steps).__name__}"
            )
        if self.anchor_steps.dtype != torch.int64:
            raise TypeError(
                f"anchor_steps must have dtype torch.int64, got {self.anchor_steps.dtype}"
            )
        if self.anchor_steps.shape != (batch_size,):
            raise ValueError(
                f"anchor_steps must have shape {(batch_size,)}, got {tuple(self.anchor_steps.shape)}"
            )
        if bool((self.anchor_steps < 0).any().item()):
            raise ValueError("anchor_steps must all be >= 0")

        if (
            not isinstance(self.starting_state_ids, tuple)
            or len(self.starting_state_ids) != batch_size
        ):
            raise ValueError(
                f"starting_state_ids must be a tuple of length {batch_size}"
            )
        for i, sid in enumerate(self.starting_state_ids):
            validate_optional_non_empty_str(sid, f"starting_state_ids[{i}]")

        if (
            not isinstance(self.query_frame_ids, tuple)
            or len(self.query_frame_ids) != batch_size
        ):
            raise ValueError(
                f"query_frame_ids must be a tuple of length {batch_size}"
            )
        for i, fid in enumerate(self.query_frame_ids):
            validate_non_empty_str(fid, f"query_frame_ids[{i}]")

        if self.exclude_exact_clones:
            if self.split_tag != "train":
                raise ValueError(
                    f"exclude_exact_clones=True is only permitted when split_tag == 'train', "
                    f"got {self.split_tag!r}"
                )
            if (
                not isinstance(self.target_frame_ids, tuple)
                or len(self.target_frame_ids) != batch_size
            ):
                raise ValueError(
                    "target_frame_ids must be a tuple of length B when exclude_exact_clones=True"
                )
            for i, fid in enumerate(self.target_frame_ids):
                validate_non_empty_str(fid, f"target_frame_ids[{i}]")
        elif self.target_frame_ids is not None:
            raise ValueError(
                "target_frame_ids must be None when exclude_exact_clones=False"
            )


def _validate_allowed_query_splits(
    splits: Sequence[str],
) -> tuple[Literal["train", "val", "test", "online"], ...]:
    if isinstance(splits, (str, bytes, bytearray)) or not isinstance(splits, Sequence):
        raise TypeError(
            f"allowed_query_splits must be a sequence of split tags, got {type(splits).__name__}"
        )
    if len(splits) == 0:
        raise ValueError("allowed_query_splits must be non-empty")
    out: list[Literal["train", "val", "test", "online"]] = []
    for item in splits:
        if not isinstance(item, str):
            raise TypeError(
                f"allowed_query_splits elements must be str, got {type(item).__name__}"
            )
        if item not in _ALLOWED_QUERY_SPLITS:
            raise ValueError(
                f"Invalid query split {item!r}, expected one of {_ALLOWED_QUERY_SPLITS}"
            )
        if item not in out:
            out.append(item)  # type: ignore[arg-type]
    return tuple(out)


class MemoryRetriever:
    """Deterministic R1/R4/R6-compliant episodic memory retriever locked to ``k0_only`` in Phase A."""

    def __init__(
        self,
        store: EpisodicMemoryStore,
        *,
        top_m: int = 4,
        sim_floor: float = 0.0,
        temperature: float = 0.1,
        w_state: float = 1.0,
        w_act: float = 0.25,
        w_surp: float = 0.10,
        w_rec: float = 0.05,
        lambda_exact: float = 0.7,
        require_exact_action: bool = True,
        retrieval_scope: Literal["k0_only"] = "k0_only",
        allowed_query_splits: tuple[
            Literal["train", "val", "test", "online"], ...
        ] = ("train", "val", "test", "online"),
        allow_online_retrieval: bool = False,
        allow_online_hit_updates: bool = False,
    ) -> None:
        if not isinstance(store, EpisodicMemoryStore):
            raise TypeError(
                f"store must be an EpisodicMemoryStore, got {type(store).__name__}"
            )
        self.store: EpisodicMemoryStore = store
        self.top_m: int = validate_int(top_m, "top_m", min_value=1)
        self.sim_floor: float = validate_finite_float(
            sim_floor, "sim_floor", min_value=-1.0, max_value=1.0
        )
        self.temperature: float = validate_finite_float(
            temperature, "temperature", strictly_positive=True
        )
        self.w_state: float = validate_finite_float(w_state, "w_state", min_value=0.0)
        self.w_act: float = validate_finite_float(w_act, "w_act", min_value=0.0)
        self.w_surp: float = validate_finite_float(w_surp, "w_surp", min_value=0.0)
        self.w_rec: float = validate_finite_float(w_rec, "w_rec", min_value=0.0)
        self.lambda_exact: float = validate_finite_float(
            lambda_exact, "lambda_exact", min_value=0.0, max_value=1.0
        )
        if not isinstance(require_exact_action, bool):
            raise TypeError(
                f"require_exact_action must be a bool, got {type(require_exact_action).__name__}"
            )
        self.require_exact_action: bool = require_exact_action
        if retrieval_scope != "k0_only":
            raise ValueError(
                f"M3 Phase A locks retrieval_scope == 'k0_only', got {retrieval_scope!r}"
            )
        self.retrieval_scope: Literal["k0_only"] = retrieval_scope
        self.allowed_query_splits = _validate_allowed_query_splits(allowed_query_splits)
        if not isinstance(allow_online_retrieval, bool):
            raise TypeError(
                f"allow_online_retrieval must be a bool, got {type(allow_online_retrieval).__name__}"
            )
        if not isinstance(allow_online_hit_updates, bool):
            raise TypeError(
                f"allow_online_hit_updates must be a bool, got {type(allow_online_hit_updates).__name__}"
            )
        self.allow_online_retrieval: bool = allow_online_retrieval
        self.allow_online_hit_updates: bool = allow_online_hit_updates

    @torch.no_grad()
    def query_step(
        self,
        query_keys: torch.Tensor,
        action_tokens: torch.Tensor,
        action_repeats: torch.Tensor,
        action_embeds: torch.Tensor | None,
        query_meta: MemoryQueryMetadata,
        *,
        k_step: int = 0,
        action_embeds_table: torch.Tensor | None = None,
        override_action_tokens: torch.Tensor | None = None,
        override_action_embeds: torch.Tensor | None = None,
        record_hits: bool = False,
    ) -> RetrievedMemoryBatch:
        """Query top-M eligible episodic memories for a single rollout step ``k_step``."""
        if not isinstance(query_keys, torch.Tensor):
            raise TypeError(
                f"query_keys must be a torch.Tensor, got {type(query_keys).__name__}"
            )
        if query_keys.dtype != torch.float32:
            raise TypeError(
                f"query_keys must have dtype torch.float32, got {query_keys.dtype}"
            )
        if query_keys.ndim != 2 or query_keys.shape[0] <= 0:
            raise ValueError(
                f"query_keys must have shape [B, D_k] with B >= 1, got {tuple(query_keys.shape)}"
            )
        batch_size, key_dim = query_keys.shape
        if key_dim != self.store.key_dim:
            raise ValueError(
                f"query_keys dim {key_dim} != store.key_dim {self.store.key_dim}"
            )
        if not bool(torch.isfinite(query_keys).all().item()):
            raise ValueError("query_keys contains NaN or Inf")

        device = query_keys.device
        if device != self.store.device:
            raise ValueError(
                f"query_keys device ({device}) must match store device ({self.store.device}); "
                "call store.to(device) at setup"
            )

        for name, tok_tensor in (
            ("action_tokens", action_tokens),
            ("action_repeats", action_repeats),
        ):
            if not isinstance(tok_tensor, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got {type(tok_tensor).__name__}"
                )
            if tok_tensor.dtype != torch.int64:
                raise TypeError(
                    f"{name} must have dtype torch.int64, got {tok_tensor.dtype}"
                )
            if tok_tensor.shape != (batch_size,):
                raise ValueError(
                    f"{name} must have shape {(batch_size,)}, got {tuple(tok_tensor.shape)}"
                )
            if tok_tensor.device != device:
                raise ValueError(
                    f"{name} device ({tok_tensor.device}) must match query_keys device ({device})"
                )

        if bool(((action_tokens < 0) | (action_tokens >= self.store.num_actions)).any().item()):
            raise ValueError(
                f"action_tokens must be in [0, {self.store.num_actions})"
            )
        if bool((action_repeats < 1).any().item()):
            raise ValueError("action_repeats must all be >= 1")

        if action_embeds is not None:
            if not isinstance(action_embeds, torch.Tensor):
                raise TypeError(
                    f"action_embeds must be a torch.Tensor or None, got {type(action_embeds).__name__}"
                )
            if action_embeds.dtype != torch.float32:
                raise TypeError(
                    f"action_embeds must have dtype torch.float32, got {action_embeds.dtype}"
                )
            if action_embeds.shape != (batch_size, self.store.latent_dim):
                raise ValueError(
                    f"action_embeds must have shape {(batch_size, self.store.latent_dim)}, "
                    f"got {tuple(action_embeds.shape)}"
                )
            if action_embeds.device != device:
                raise ValueError(
                    f"action_embeds device ({action_embeds.device}) must match query_keys device ({device})"
                )
            if not bool(torch.isfinite(action_embeds).all().item()):
                raise ValueError("action_embeds contains NaN or Inf")

        if not isinstance(query_meta, MemoryQueryMetadata):
            raise TypeError(
                f"query_meta must be a MemoryQueryMetadata, got {type(query_meta).__name__}"
            )
        if len(query_meta.env_ids) != batch_size:
            raise ValueError(
                f"query_meta batch size ({len(query_meta.env_ids)}) != query_keys batch size ({batch_size})"
            )
        if query_meta.split_tag not in self.allowed_query_splits:
            raise ValueError(
                f"query_meta.split_tag={query_meta.split_tag!r} not in allowed_query_splits={self.allowed_query_splits}"
            )

        k_val = validate_int(k_step, "k_step", min_value=0)
        if self.retrieval_scope != "k0_only":
            raise ValueError(
                f"M3 Phase A locks retrieval_scope == 'k0_only', got {self.retrieval_scope!r}"
            )

        if not isinstance(record_hits, bool):
            raise TypeError(
                f"record_hits must be a bool, got {type(record_hits).__name__}"
            )
        if record_hits and query_meta.split_tag in ("val", "test"):
            raise ValueError(
                f"record_hits=True is strictly forbidden during split_tag={query_meta.split_tag!r}"
            )
        if (
            record_hits
            and query_meta.split_tag == "online"
            and not self.allow_online_hit_updates
        ):
            raise ValueError(
                "record_hits=True on split_tag='online' requires allow_online_hit_updates=True"
            )

        if override_action_tokens is not None:
            if not isinstance(override_action_tokens, torch.Tensor):
                raise TypeError(
                    f"override_action_tokens must be a torch.Tensor, got {type(override_action_tokens).__name__}"
                )
            if override_action_tokens.dtype != torch.int64:
                raise TypeError(
                    f"override_action_tokens must have dtype torch.int64, got {override_action_tokens.dtype}"
                )
            if override_action_tokens.shape != (batch_size,):
                raise ValueError(
                    f"override_action_tokens must have shape {(batch_size,)}, "
                    f"got {tuple(override_action_tokens.shape)}"
                )
            if override_action_tokens.device != device:
                raise ValueError(
                    f"override_action_tokens device ({override_action_tokens.device}) != query_keys device ({device})"
                )
            if bool(
                (
                    (override_action_tokens < 0)
                    | (override_action_tokens >= self.store.num_actions)
                )
                .any()
                .item()
            ):
                raise ValueError(
                    f"override_action_tokens must be in [0, {self.store.num_actions})"
                )

        if override_action_embeds is not None:
            if not isinstance(override_action_embeds, torch.Tensor):
                raise TypeError(
                    f"override_action_embeds must be a torch.Tensor, got {type(override_action_embeds).__name__}"
                )
            if override_action_embeds.dtype != torch.float32:
                raise TypeError(
                    f"override_action_embeds must have dtype torch.float32, got {override_action_embeds.dtype}"
                )
            if override_action_embeds.shape != (batch_size, self.store.latent_dim):
                raise ValueError(
                    f"override_action_embeds must have shape {(batch_size, self.store.latent_dim)}, "
                    f"got {tuple(override_action_embeds.shape)}"
                )
            if override_action_embeds.device != device:
                raise ValueError(
                    f"override_action_embeds device ({override_action_embeds.device}) != query_keys device ({device})"
                )
            if not bool(torch.isfinite(override_action_embeds).all().item()):
                raise ValueError("override_action_embeds contains NaN or Inf")

        if action_embeds_table is not None:
            if not isinstance(action_embeds_table, torch.Tensor):
                raise TypeError(
                    f"action_embeds_table must be a torch.Tensor, got {type(action_embeds_table).__name__}"
                )
            if action_embeds_table.dtype != torch.float32:
                raise TypeError(
                    f"action_embeds_table must have dtype torch.float32, got {action_embeds_table.dtype}"
                )
            expected_tbl = (self.store.num_actions, self.store.latent_dim)
            if action_embeds_table.shape != expected_tbl:
                raise ValueError(
                    f"action_embeds_table must have shape {expected_tbl}, "
                    f"got {tuple(action_embeds_table.shape)}"
                )
            if action_embeds_table.device != device:
                raise ValueError(
                    f"action_embeds_table device ({action_embeds_table.device}) != query_keys device ({device})"
                )
            if not bool(torch.isfinite(action_embeds_table).all().item()):
                raise ValueError("action_embeds_table contains NaN or Inf")

        # Phase A k=0 lock & empty store fast path.
        store_len = len(self.store)
        if k_val > 0 or store_len == 0:
            return RetrievedMemoryBatch.empty(
                batch_size,
                self.top_m,
                self.store.value_num_tokens,
                self.store.latent_dim,
                device=device,
            )

        eff_action = (
            override_action_tokens if override_action_tokens is not None else action_tokens
        )
        eff_action_embed = (
            override_action_embeds if override_action_embeds is not None else action_embeds
        )

        # Build structural eligibility mask E_struct [B, L] using vectorized interned codes.
        (
            mem_split_codes,
            mem_env_codes,
            mem_ep_codes,
            _mem_start_codes,
            _mem_obs_codes,
            _mem_next_obs_codes,
        ) = self.store.intern_codes_view()
        (
            src_ep_codes,
            src_step_ids,
            src_start_codes,
            src_obs_codes,
            src_next_obs_codes,
        ) = self.store.source_provenance_codes_view()
        mem_actions = self.store.action_tokens_view()
        mem_repeats = self.store.action_repeats_view()

        q_env_codes = torch.tensor(
            [self.store.lookup_env_code(e) for e in query_meta.env_ids],
            dtype=torch.int64,
            device=device,
        )
        q_ep_codes = torch.tensor(
            [self.store.lookup_episode_code(ep) for ep in query_meta.episode_keys],
            dtype=torch.int64,
            device=device,
        )
        q_anchors = query_meta.anchor_steps.to(device=device)

        src_valid = src_ep_codes.unsqueeze(0) >= 0

        # R6 split policy + R1 multi-source conservative isolation.
        if query_meta.split_tag == "online" and self.allow_online_retrieval:
            online_src_ok = (~src_valid) | (
                (src_ep_codes.unsqueeze(0) == q_ep_codes.view(batch_size, 1, 1))
                & (src_step_ids.unsqueeze(0) < q_anchors.view(batch_size, 1, 1))
            )
            online_same_ep_causal = (mem_split_codes.unsqueeze(0) == 1) & online_src_ok.all(dim=-1)
            e_split = (mem_split_codes.unsqueeze(0) == 0) | online_same_ep_causal
        else:
            e_split = (mem_split_codes == 0).unsqueeze(0).expand(batch_size, store_len)

        e_env_rep = (mem_env_codes.unsqueeze(0) == q_env_codes.unsqueeze(1)) & (
            mem_repeats.unsqueeze(0) == action_repeats.unsqueeze(1)
        )
        e_causal = ~(
            (src_ep_codes.unsqueeze(0) == q_ep_codes.view(batch_size, 1, 1))
            & (src_step_ids.unsqueeze(0) >= q_anchors.view(batch_size, 1, 1))
        ).any(dim=-1)

        has_start = torch.tensor(
            [s is not None for s in query_meta.starting_state_ids],
            dtype=torch.bool,
            device=device,
        )
        q_start_codes = torch.tensor(
            [self.store.lookup_start_state_code(s) for s in query_meta.starting_state_ids],
            dtype=torch.int64,
            device=device,
        )
        any_sibling_match = (
            src_start_codes.unsqueeze(0) == q_start_codes.view(batch_size, 1, 1)
        ).any(dim=-1)
        e_sibling = (~has_start.unsqueeze(1)) | (~any_sibling_match)

        e_struct = e_split & e_env_rep & e_causal & e_sibling

        if query_meta.exclude_exact_clones and query_meta.target_frame_ids is not None:
            q_obs_codes = torch.tensor(
                [self.store.lookup_frame_code(f) for f in query_meta.query_frame_ids],
                dtype=torch.int64,
                device=device,
            )
            q_next_codes = torch.tensor(
                [self.store.lookup_frame_code(f) for f in query_meta.target_frame_ids],
                dtype=torch.int64,
                device=device,
            )
            any_clone_frames = (
                (src_obs_codes.unsqueeze(0) == q_obs_codes.view(batch_size, 1, 1))
                & (src_next_obs_codes.unsqueeze(0) == q_next_codes.view(batch_size, 1, 1))
            ).any(dim=-1)
            is_exact_clone = (
                mem_actions.unsqueeze(0) == eff_action.unsqueeze(1)
            ) & any_clone_frames
            e_struct = e_struct & (~is_exact_clone)

        m_exact = mem_actions.unsqueeze(0) == eff_action.unsqueeze(1)
        if self.require_exact_action:
            e_struct = e_struct & m_exact

        # State similarity s_state [B, L].
        q_norm = F.normalize(query_keys.detach(), p=2, dim=-1, eps=1e-8)
        s_state = torch.clamp(
            torch.matmul(q_norm, self.store.state_keys_view().t()), -1.0, 1.0
        )

        tilde_e = e_struct & (s_state >= self.sim_floor)
        if not bool(tilde_e.any().item()):
            return RetrievedMemoryBatch.empty(
                batch_size,
                self.top_m,
                self.store.value_num_tokens,
                self.store.latent_dim,
                device=device,
            )

        # Action similarity s_act [B, L].
        m_rep_f = (mem_repeats.unsqueeze(0) == action_repeats.unsqueeze(1)).to(
            dtype=torch.float32
        )
        m_exact_f = m_exact.to(dtype=torch.float32)
        if (
            self.lambda_exact < 1.0
            and eff_action_embed is not None
            and action_embeds_table is not None
        ):
            mem_act_vecs = action_embeds_table[mem_actions]  # [L, D]
            mem_norms = mem_act_vecs.norm(p=2, dim=-1, keepdim=True)
            q_act_norms = eff_action_embed.detach().norm(p=2, dim=-1, keepdim=True)
            mem_unit = torch.where(
                mem_norms > 1e-8,
                mem_act_vecs / mem_norms.clamp_min(1e-8),
                torch.zeros_like(mem_act_vecs),
            )
            q_act_unit = torch.where(
                q_act_norms > 1e-8,
                eff_action_embed.detach() / q_act_norms.clamp_min(1e-8),
                torch.zeros_like(eff_action_embed),
            )
            c_act = torch.clamp(torch.matmul(q_act_unit, mem_unit.t()), -1.0, 1.0)
            s_act = m_rep_f * (
                self.lambda_exact * m_exact_f + (1.0 - self.lambda_exact) * c_act
            )
        else:
            s_act = m_rep_f * m_exact_f

        # Surprise contribution [L] -> [1, L].
        mem_surprise = self.store.surprise_view()
        g_surp = torch.tanh(torch.clamp(mem_surprise, -10.0, 10.0)).unsqueeze(0)

        # Recency contribution [L] -> [1, L].
        c_clk = self.store.logical_clock
        raw_age = torch.clamp(c_clk - self.store.last_used_step_view(), min=0).to(
            dtype=torch.float32
        )
        max_age = float(max(1, int(raw_age.max().item())))
        age_norm = (raw_age / max_age).unsqueeze(0)

        score = (
            self.w_state * s_state
            + self.w_act * s_act
            + self.w_surp * g_surp
            - self.w_rec * age_norm
        )

        # Strict validity-first partition + deterministic (score DESC, memory_idx ASC) tie-break (R7).
        # Stage 1 sorts all finite scores DESC with stable memory_idx ASC tie-break;
        # Stage 2 stable-sorts validity DESC so every valid slot strictly precedes every invalid slot.
        safe_score_for_sort = torch.where(tilde_e, score, torch.zeros_like(score))
        sorted_scores_1, sorted_idx_1 = torch.sort(
            safe_score_for_sort, dim=-1, descending=True, stable=True
        )
        valid_1 = tilde_e.gather(1, sorted_idx_1).to(dtype=torch.float32)
        _, order_2 = torch.sort(valid_1, dim=-1, descending=True, stable=True)
        sorted_idx = sorted_idx_1.gather(1, order_2)
        sorted_scores = sorted_scores_1.gather(1, order_2)

        k_take = min(self.top_m, store_len)
        sel_idx = sorted_idx[:, :k_take]
        sel_valid = tilde_e.gather(1, sel_idx)
        sel_scores = sorted_scores[:, :k_take]

        if k_take < self.top_m:
            pad_len = self.top_m - k_take
            sel_idx = torch.cat(
                [
                    sel_idx,
                    torch.full(
                        (batch_size, pad_len), -1, dtype=torch.int64, device=device
                    ),
                ],
                dim=-1,
            )
            sel_valid = torch.cat(
                [
                    sel_valid,
                    torch.zeros(
                        (batch_size, pad_len), dtype=torch.bool, device=device
                    ),
                ],
                dim=-1,
            )
            sel_scores = torch.cat(
                [
                    sel_scores,
                    torch.zeros(
                        (batch_size, pad_len), dtype=torch.float32, device=device
                    ),
                ],
                dim=-1,
            )

        retrieved_indices = torch.where(
            sel_valid, sel_idx, sel_idx.new_full((), -1)
        )
        safe_idx = retrieved_indices.clamp_min(0)

        logits = sel_scores / self.temperature
        weights = safe_masked_softmax(logits, sel_valid, dim=-1)

        outcome_deltas = self.store.outcome_deltas_view()[
            safe_idx
        ] * sel_valid.unsqueeze(-1).unsqueeze(-1).to(dtype=torch.float32)

        row_has_mem = sel_valid.any(dim=-1)
        sel_state_sims = s_state.gather(1, safe_idx)
        masked_sims = torch.where(
            sel_valid, sel_state_sims, sel_state_sims.new_full((), -2.0)
        )
        max_similarity = torch.where(
            row_has_mem,
            masked_sims.max(dim=-1).values,
            sel_state_sims.new_zeros((batch_size,)),
        )

        sel_surp = mem_surprise[safe_idx] * sel_valid.to(dtype=torch.float32)
        mean_surprise = torch.where(
            row_has_mem,
            (weights * sel_surp).sum(dim=-1),
            weights.new_zeros((batch_size,)),
        )

        if record_hits:
            self.store.record_hits(
                retrieved_indices[sel_valid],
                allow_online_hit_updates=self.allow_online_hit_updates,
            )

        return RetrievedMemoryBatch(
            outcome_deltas=outcome_deltas.contiguous(),
            weights=weights.contiguous(),
            valid_mask=sel_valid.contiguous(),
            max_similarity=max_similarity.contiguous(),
            mean_surprise=mean_surprise.contiguous(),
            retrieved_indices=retrieved_indices.contiguous(),
        )
