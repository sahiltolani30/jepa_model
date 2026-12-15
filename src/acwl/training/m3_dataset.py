"""Causal, non-crossing M3 sequence dataset sampler with R3/R4 isolation metadata."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from acwl.data.storage import EpisodeKey, EpisodeReplayStore, _validate_positive_int
from acwl.memory.ops import (
    validate_episode_key,
    validate_int,
    validate_non_empty_str,
    validate_optional_non_empty_str,
)
from acwl.memory.retriever import MemoryQueryMetadata

_ALLOWED_DATASET_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class M3SequenceBatch:
    """Causal M3 sequence batch retaining episode, anchor, sibling, and clone metadata."""

    context_obs: torch.Tensor
    context_actions: torch.Tensor
    context_mask: torch.Tensor
    rollout_actions: torch.Tensor
    action_repeats: torch.Tensor
    target_obs: torch.Tensor
    valid_mask: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    episode_keys: tuple[EpisodeKey, ...]
    step_ids: torch.Tensor
    context_obs_frame_ids: tuple[tuple[str, ...], ...]
    target_obs_frame_ids: tuple[tuple[str, ...], ...]
    starting_state_ids: tuple[str | None, ...]
    split_tag: Literal["train", "val", "test"]
    counterfactual_anchor_steps: tuple[int | None, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.split_tag, str):
            raise TypeError(
                f"split_tag must be a str, got {type(self.split_tag).__name__}"
            )
        if self.split_tag not in _ALLOWED_DATASET_SPLITS:
            raise ValueError(
                f"split_tag must be one of {_ALLOWED_DATASET_SPLITS}, got {self.split_tag!r}"
            )

        if not isinstance(self.context_obs, torch.Tensor):
            raise TypeError(
                f"context_obs must be a torch.Tensor, got {type(self.context_obs).__name__}"
            )
        if self.context_obs.ndim != 5 or self.context_obs.shape[-1] != 3:
            raise ValueError(
                f"context_obs must have shape [B, K, H_img, W_img, 3], got {tuple(self.context_obs.shape)}"
            )
        if self.context_obs.dtype != torch.uint8:
            raise TypeError(
                f"context_obs must have dtype uint8, got {self.context_obs.dtype}"
            )
        bsz, ctx_len, h_img, w_img, _ = self.context_obs.shape
        if bsz < 1 or ctx_len < 1 or h_img < 1 or w_img < 1:
            raise ValueError(
                f"context_obs dimensions must all be >= 1, got {tuple(self.context_obs.shape)}"
            )

        if not isinstance(self.target_obs, torch.Tensor):
            raise TypeError(
                f"target_obs must be a torch.Tensor, got {type(self.target_obs).__name__}"
            )
        if (
            self.target_obs.ndim != 5
            or self.target_obs.shape[0] != bsz
            or self.target_obs.shape[1] < 1
            or self.target_obs.shape[2:] != (h_img, w_img, 3)
        ):
            raise ValueError(
                f"target_obs must have shape [B={bsz}, H>=1, {h_img}, {w_img}, 3], "
                f"got {tuple(self.target_obs.shape)}"
            )
        if self.target_obs.dtype != torch.uint8:
            raise TypeError(
                f"target_obs must have dtype uint8, got {self.target_obs.dtype}"
            )
        horizon = self.target_obs.shape[1]

        expected_ctx_act_len = max(ctx_len - 1, 0)
        if not isinstance(self.context_actions, torch.Tensor):
            raise TypeError(
                f"context_actions must be a torch.Tensor, got {type(self.context_actions).__name__}"
            )
        if self.context_actions.dtype != torch.int64:
            raise TypeError(
                f"context_actions must have dtype int64, got {self.context_actions.dtype}"
            )
        if self.context_actions.shape != (bsz, expected_ctx_act_len):
            raise ValueError(
                f"context_actions must have shape {(bsz, expected_ctx_act_len)}, "
                f"got {tuple(self.context_actions.shape)}"
            )

        if not isinstance(self.context_mask, torch.Tensor):
            raise TypeError(
                f"context_mask must be a torch.Tensor, got {type(self.context_mask).__name__}"
            )
        if self.context_mask.dtype != torch.bool:
            raise TypeError(
                f"context_mask must have dtype bool, got {self.context_mask.dtype}"
            )
        if self.context_mask.shape != (bsz, ctx_len):
            raise ValueError(
                f"context_mask must have shape {(bsz, ctx_len)}, "
                f"got {tuple(self.context_mask.shape)}"
            )
        if not bool(self.context_mask[:, -1].all().item()):
            raise ValueError(
                "context_mask[:, -1] must be all True for mandatory anchor frame o_t"
            )

        for name, tensor in (
            ("rollout_actions", self.rollout_actions),
            ("action_repeats", self.action_repeats),
            ("step_ids", self.step_ids),
        ):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
                )
            if tensor.dtype != torch.int64:
                raise TypeError(f"{name} must have dtype int64, got {tensor.dtype}")
            if tensor.shape != (bsz, horizon):
                raise ValueError(
                    f"{name} must have shape {(bsz, horizon)}, got {tuple(tensor.shape)}"
                )

        if not bool((self.action_repeats >= 1).all().item()):
            raise ValueError("action_repeats must all be >= 1")

        for name, tensor in (
            ("valid_mask", self.valid_mask),
            ("terminated", self.terminated),
            ("truncated", self.truncated),
        ):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
                )
            if tensor.dtype != torch.bool:
                raise TypeError(f"{name} must have dtype bool, got {tensor.dtype}")
            if tensor.shape != (bsz, horizon):
                raise ValueError(
                    f"{name} must have shape {(bsz, horizon)}, got {tuple(tensor.shape)}"
                )

        if bool((self.valid_mask[:, 0] & (self.step_ids[:, 0] < 0)).any().item()):
            raise ValueError("step_ids[:, 0] must be >= 0 whenever valid_mask[:, 0] is True")
        if bool((self.step_ids[self.valid_mask] < 0).any().item()):
            raise ValueError("step_ids on valid_mask == True positions must be >= 0")
        if bool((self.step_ids[~self.valid_mask] != -1).any().item()):
            raise ValueError("step_ids on valid_mask == False positions must be -1")

        device = self.context_obs.device
        for name, tensor in (
            ("context_actions", self.context_actions),
            ("context_mask", self.context_mask),
            ("rollout_actions", self.rollout_actions),
            ("action_repeats", self.action_repeats),
            ("target_obs", self.target_obs),
            ("valid_mask", self.valid_mask),
            ("terminated", self.terminated),
            ("truncated", self.truncated),
            ("step_ids", self.step_ids),
        ):
            if tensor.device != device:
                raise ValueError(
                    f"{name} device ({tensor.device}) must match context_obs device ({device})"
                )

        if not isinstance(self.episode_keys, tuple) or len(self.episode_keys) != bsz:
            raise ValueError(
                f"episode_keys must be a tuple of length {bsz}"
            )
        validated_eps = tuple(
            validate_episode_key(ep, f"episode_keys[{idx}]")
            for idx, ep in enumerate(self.episode_keys)
        )
        object.__setattr__(self, "episode_keys", validated_eps)

        if (
            not isinstance(self.context_obs_frame_ids, tuple)
            or len(self.context_obs_frame_ids) != bsz
        ):
            raise ValueError(
                f"context_obs_frame_ids must be a tuple of length {bsz}"
            )
        ctx_mask_cpu = self.context_mask.detach().cpu().tolist()
        for b_idx, row in enumerate(self.context_obs_frame_ids):
            if not isinstance(row, tuple) or len(row) != ctx_len:
                raise ValueError(
                    f"context_obs_frame_ids[{b_idx}] must be a tuple of length {ctx_len}"
                )
            for k_idx, fid in enumerate(row):
                if not isinstance(fid, str):
                    raise TypeError(
                        f"context_obs_frame_ids[{b_idx}][{k_idx}] must be str, got {type(fid).__name__}"
                    )
                if ctx_mask_cpu[b_idx][k_idx] and not fid:
                    raise ValueError(
                        f"context_obs_frame_ids[{b_idx}][{k_idx}] must be non-empty when context_mask is True"
                    )

        if (
            not isinstance(self.target_obs_frame_ids, tuple)
            or len(self.target_obs_frame_ids) != bsz
        ):
            raise ValueError(
                f"target_obs_frame_ids must be a tuple of length {bsz}"
            )
        valid_mask_cpu = self.valid_mask.detach().cpu().tolist()
        for b_idx, row in enumerate(self.target_obs_frame_ids):
            if not isinstance(row, tuple) or len(row) != horizon:
                raise ValueError(
                    f"target_obs_frame_ids[{b_idx}] must be a tuple of length {horizon}"
                )
            for h_idx, fid in enumerate(row):
                if not isinstance(fid, str):
                    raise TypeError(
                        f"target_obs_frame_ids[{b_idx}][{h_idx}] must be str, got {type(fid).__name__}"
                    )
                if valid_mask_cpu[b_idx][h_idx] and not fid:
                    raise ValueError(
                        f"target_obs_frame_ids[{b_idx}][{h_idx}] must be non-empty when valid_mask is True"
                    )

        if (
            not isinstance(self.starting_state_ids, tuple)
            or len(self.starting_state_ids) != bsz
        ):
            raise ValueError(
                f"starting_state_ids must be a tuple of length {bsz}"
            )
        for b_idx, sid in enumerate(self.starting_state_ids):
            validate_optional_non_empty_str(sid, f"starting_state_ids[{b_idx}]")
        if self.counterfactual_anchor_steps is not None:
            if (
                not isinstance(self.counterfactual_anchor_steps, tuple)
                or len(self.counterfactual_anchor_steps) != bsz
            ):
                raise ValueError(
                    f"counterfactual_anchor_steps must be a tuple of length {bsz} or None"
                )
            for b_idx, anchor_step in enumerate(self.counterfactual_anchor_steps):
                if anchor_step is not None:
                    validate_int(
                        anchor_step,
                        f"counterfactual_anchor_steps[{b_idx}]",
                        min_value=0,
                    )

    def to(self, device: torch.device | str) -> M3SequenceBatch:
        """Move all tensor fields of the batch to ``device``."""
        target_dev = torch.device(device)
        if target_dev == self.context_obs.device:
            return self
        return M3SequenceBatch(
            context_obs=self.context_obs.to(target_dev),
            context_actions=self.context_actions.to(target_dev),
            context_mask=self.context_mask.to(target_dev),
            rollout_actions=self.rollout_actions.to(target_dev),
            action_repeats=self.action_repeats.to(target_dev),
            target_obs=self.target_obs.to(target_dev),
            valid_mask=self.valid_mask.to(target_dev),
            terminated=self.terminated.to(target_dev),
            truncated=self.truncated.to(target_dev),
            episode_keys=self.episode_keys,
            step_ids=self.step_ids.to(target_dev),
            context_obs_frame_ids=self.context_obs_frame_ids,
            target_obs_frame_ids=self.target_obs_frame_ids,
            starting_state_ids=self.starting_state_ids,
            split_tag=self.split_tag,
            counterfactual_anchor_steps=self.counterfactual_anchor_steps,
        )

    def to_query_metadata(self, *, for_training: bool) -> MemoryQueryMetadata:
        """Build R3/R4-isolated ``MemoryQueryMetadata``, stripping targets in eval."""
        if not isinstance(for_training, bool):
            raise TypeError(
                f"for_training must be a bool, got {type(for_training).__name__}"
            )
        if for_training and self.split_tag != "train":
            raise ValueError(
                f"to_query_metadata(for_training=True) requires split_tag == 'train', got {self.split_tag!r}"
            )
        if not bool(self.valid_mask[:, 0].all().item()):
            raise ValueError(
                "valid_mask[:, 0] must be all True to construct anchor_steps for retrieval"
            )
        anchor_steps = self.step_ids[:, 0].detach().clone()
        if bool((anchor_steps < 0).any().item()):
            raise ValueError("anchor_steps (step_ids[:, 0]) must all be >= 0")

        env_ids = tuple(ep[0] for ep in self.episode_keys)
        query_frame_ids = tuple(row[-1] for row in self.context_obs_frame_ids)
        target_frame_ids = (
            tuple(row[0] for row in self.target_obs_frame_ids)
            if for_training
            else None
        )
        return MemoryQueryMetadata(
            env_ids=env_ids,
            split_tag=self.split_tag,
            episode_keys=self.episode_keys,
            anchor_steps=anchor_steps,
            starting_state_ids=self.starting_state_ids,
            query_frame_ids=query_frame_ids,
            target_frame_ids=target_frame_ids,
            exclude_exact_clones=for_training,
        )


@dataclass(frozen=True)
class _M3AnchorRef:
    episode_key: EpisodeKey
    chain_idx: int
    pos: int


def _load_counterfactual_index_metadata(
    index_path: str | Path,
) -> tuple[dict[EpisodeKey, str], dict[EpisodeKey, str], dict[EpisodeKey, int]]:
    """Load ``episode_key -> (starting_state_id, split, anchor_step_id)`` from counterfactual index."""
    path = Path(index_path)
    if not path.exists():
        raise FileNotFoundError(f"Counterfactual index not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
        raise ValueError(
            f"Counterfactual index at {path} must be a JSON object with a 'samples' list"
        )
    sid_by_ep: dict[EpisodeKey, str] = {}
    split_by_ep: dict[EpisodeKey, str] = {}
    anchor_by_ep: dict[EpisodeKey, int] = {}
    for idx, sample in enumerate(payload["samples"]):
        if not isinstance(sample, dict):
            raise ValueError(f"samples[{idx}] in {path} must be a dict")
        if "episode_key" in sample:
            raw_ep = sample["episode_key"]
            ep = validate_episode_key(
                tuple(raw_ep) if isinstance(raw_ep, list) else raw_ep,
                f"samples[{idx}].episode_key",
            )
        else:
            ep = validate_episode_key(
                (sample.get("env_id"), sample.get("run_id"), sample.get("episode_id")),
                f"samples[{idx}]",
            )
        sid = validate_non_empty_str(
            sample.get("starting_state_id"), f"samples[{idx}].starting_state_id"
        )
        split = validate_non_empty_str(sample.get("split"), f"samples[{idx}].split")
        anchor_step = validate_int(
            sample.get("anchor_step_id"), f"samples[{idx}].anchor_step_id", min_value=0
        )
        if ep in sid_by_ep and (
            sid_by_ep[ep] != sid
            or split_by_ep[ep] != split
            or anchor_by_ep[ep] != anchor_step
        ):
            raise ValueError(
                f"Conflicting counterfactual index metadata for episode {ep}"
            )
        sid_by_ep[ep] = sid
        split_by_ep[ep] = split
        anchor_by_ep[ep] = anchor_step
    return sid_by_ep, split_by_ep, anchor_by_ep


def _load_counterfactual_index_mapping(
    index_path: str | Path,
) -> tuple[dict[EpisodeKey, str], dict[EpisodeKey, str]]:
    """Load ``episode_key -> (starting_state_id, split)`` from counterfactual_index.json."""
    sid_by_ep, split_by_ep, _ = _load_counterfactual_index_metadata(index_path)
    return sid_by_ep, split_by_ep


class M3ReplaySampler:
    """Lazy causal sequence sampler over ``EpisodeReplayStore`` yielding ``M3SequenceBatch``."""

    def __init__(
        self,
        store: EpisodeReplayStore,
        *,
        context_length: int,
        horizon: int,
        split_tag: Literal["train", "val", "test"],
        episode_keys: Collection[EpisodeKey] | None = None,
        exclude_episode_keys: Collection[EpisodeKey] | None = None,
        env_id: str | None = None,
        run_id: str | None = None,
        counterfactual_index_path: str | Path | None = None,
        starting_state_id_by_episode: Mapping[EpisodeKey, str] | None = None,
        anchor_step_by_episode: Mapping[EpisodeKey, int] | None = None,
    ) -> None:
        if not isinstance(store, EpisodeReplayStore):
            raise TypeError(
                f"store must be an EpisodeReplayStore, got {type(store).__name__}"
            )
        if not isinstance(split_tag, str):
            raise TypeError(
                f"split_tag must be a str, got {type(split_tag).__name__}"
            )
        if split_tag not in _ALLOWED_DATASET_SPLITS:
            raise ValueError(
                f"split_tag must be one of {_ALLOWED_DATASET_SPLITS}, got {split_tag!r}"
            )
        for arg_name, arg_val in (
            ("episode_keys", episode_keys),
            ("exclude_episode_keys", exclude_episode_keys),
        ):
            if arg_val is not None and (
                isinstance(arg_val, (str, bytes, bytearray, Mapping))
                or not isinstance(arg_val, Collection)
            ):
                raise TypeError(
                    f"{arg_name} must be a collection of EpisodeKeys or None, got {type(arg_val).__name__}"
                )

        self._store = store
        self._context_length = _validate_positive_int(
            context_length, "context_length", minimum=1
        )
        self._horizon = _validate_positive_int(horizon, "horizon", minimum=1)
        self._split_tag: Literal["train", "val", "test"] = split_tag  # type: ignore[assignment]
        self._env_id = env_id
        self._run_id = run_id

        grouped = store._filtered_episode_chains(
            env_id=env_id,
            run_id=run_id,
            episode_keys=episode_keys,
            exclude_episode_keys=exclude_episode_keys,
        )
        if not grouped:
            raise ValueError("No valid transitions available for M3ReplaySampler")

        self._chains: list[list[int]] = []
        self._samples: list[_M3AnchorRef] = []
        all_indices: list[int] = []
        covered_eps: set[EpisodeKey] = set()
        for ep_key, ep_chains in grouped:
            for chain in ep_chains:
                if not chain:
                    continue
                chain_idx = len(self._chains)
                self._chains.append(list(chain))
                all_indices.extend(chain)
                covered_eps.add(ep_key)
                for pos in range(len(chain)):
                    self._samples.append(
                        _M3AnchorRef(episode_key=ep_key, chain_idx=chain_idx, pos=pos)
                    )

        if not self._samples:
            raise ValueError("No valid transitions available for M3ReplaySampler")

        store._assert_uniform_resolution(all_indices, context="M3ReplaySampler")
        first_meta = store._meta_records[all_indices[0]]
        self._obs_shape: tuple[int, int, int] = tuple(
            int(d) for d in first_meta["obs_shape"]
        )

        sid_map: dict[EpisodeKey, str] = {}
        anchor_map: dict[EpisodeKey, int] = {}
        if counterfactual_index_path is not None:
            cf_sid_by_ep, cf_split_by_ep, cf_anchor_by_ep = _load_counterfactual_index_metadata(
                counterfactual_index_path
            )
            for ep_key in sorted(covered_eps):
                if ep_key in cf_split_by_ep and cf_split_by_ep[ep_key] != self._split_tag:
                    raise ValueError(
                        f"Counterfactual split contamination for {ep_key}: "
                        f"index split is {cf_split_by_ep[ep_key]!r}, "
                        f"sampler split_tag is {self._split_tag!r}"
                    )
                if ep_key in cf_sid_by_ep:
                    sid_map[ep_key] = cf_sid_by_ep[ep_key]
                if ep_key in cf_anchor_by_ep:
                    anchor_map[ep_key] = cf_anchor_by_ep[ep_key]

        if starting_state_id_by_episode is not None:
            if not isinstance(starting_state_id_by_episode, Mapping):
                raise TypeError(
                    "starting_state_id_by_episode must be a Mapping[EpisodeKey, str] or None"
                )
            for raw_ep, raw_sid in starting_state_id_by_episode.items():
                ep = validate_episode_key(raw_ep, "starting_state_id_by_episode key")
                sid = validate_non_empty_str(
                    raw_sid, f"starting_state_id_by_episode[{ep!r}]"
                )
                if ep in sid_map and sid_map[ep] != sid:
                    raise ValueError(
                        f"Conflicting starting_state_id for {ep}: "
                        f"counterfactual index has {sid_map[ep]!r}, mapping has {sid!r}"
                    )
                sid_map[ep] = sid

        if anchor_step_by_episode is not None:
            if not isinstance(anchor_step_by_episode, Mapping):
                raise TypeError(
                    "anchor_step_by_episode must be a Mapping[EpisodeKey, int] or None"
                )
            for raw_ep, raw_anchor in anchor_step_by_episode.items():
                ep = validate_episode_key(raw_ep, "anchor_step_by_episode key")
                anc = validate_int(
                    raw_anchor, f"anchor_step_by_episode[{ep!r}]", min_value=0
                )
                if ep in anchor_map and anchor_map[ep] != anc:
                    raise ValueError(
                        f"Conflicting anchor_step_id for {ep}: "
                        f"counterfactual index has {anchor_map[ep]}, mapping has {anc}"
                    )
                anchor_map[ep] = anc

        self._starting_state_id_by_episode: dict[EpisodeKey, str] = sid_map
        self._anchor_step_by_episode: dict[EpisodeKey, int] = anchor_map

    @property
    def starting_state_id_by_episode(self) -> dict[EpisodeKey, str]:
        return dict(self._starting_state_id_by_episode)

    @property
    def anchor_step_by_episode(self) -> dict[EpisodeKey, int]:
        return dict(self._anchor_step_by_episode)

    @property
    def context_length(self) -> int:
        return self._context_length

    @property
    def horizon(self) -> int:
        return self._horizon

    @property
    def obs_shape(self) -> tuple[int, int, int]:
        return self._obs_shape

    @property
    def split_tag(self) -> Literal["train", "val", "test"]:
        return self._split_tag

    @property
    def episode_keys(self) -> tuple[EpisodeKey, ...]:
        """Return canonical sorted unique EpisodeKeys covered by this sampler."""
        return tuple(sorted({ref.episode_key for ref in self._samples}))

    def __len__(self) -> int:
        return len(self._samples)

    def _build_batch(self, sample_indices: list[int]) -> M3SequenceBatch:
        bsz = len(sample_indices)
        k = self._context_length
        h = self._horizon
        h_img, w_img, channels = self._obs_shape

        context_obs = np.zeros((bsz, k, h_img, w_img, channels), dtype=np.uint8)
        context_actions = np.zeros((bsz, max(k - 1, 0)), dtype=np.int64)
        context_mask = np.zeros((bsz, k), dtype=bool)
        rollout_actions = np.zeros((bsz, h), dtype=np.int64)
        action_repeats = np.ones((bsz, h), dtype=np.int64)
        target_obs = np.zeros((bsz, h, h_img, w_img, channels), dtype=np.uint8)
        valid_mask = np.zeros((bsz, h), dtype=bool)
        terminated = np.zeros((bsz, h), dtype=bool)
        truncated = np.zeros((bsz, h), dtype=bool)
        step_ids = np.full((bsz, h), -1, dtype=np.int64)
        ep_keys: list[EpisodeKey] = []
        ctx_frame_ids: list[tuple[str, ...]] = []
        tgt_frame_ids: list[tuple[str, ...]] = []
        starting_sids: list[str | None] = []
        cf_anchors: list[int | None] = []

        meta_records = self._store._meta_records

        for b_idx, s_idx in enumerate(sample_indices):
            ref = self._samples[s_idx]
            chain = self._chains[ref.chain_idx]
            pos = ref.pos
            ep_keys.append(ref.episode_key)
            starting_sids.append(
                self._starting_state_id_by_episode.get(ref.episode_key, None)
            )
            cf_anchors.append(
                self._anchor_step_by_episode.get(ref.episode_key, None)
            )

            ctx_fids = [""] * k
            ctx_start = max(0, pos - k + 1)
            n_valid_ctx = pos - ctx_start + 1
            slot_offset = k - n_valid_ctx
            for offset in range(n_valid_ctx):
                c_pos = ctx_start + offset
                slot = slot_offset + offset
                c_meta = meta_records[chain[c_pos]]
                fid = str(c_meta["obs_frame_id"])
                frame = self._store.get_frame(fid)
                if frame.shape != self._obs_shape:
                    raise ValueError(
                        f"Mixed observation shape in context: expected {self._obs_shape}, got {frame.shape}"
                    )
                context_obs[b_idx, slot] = frame
                context_mask[b_idx, slot] = True
                ctx_fids[slot] = fid
                if k > 1 and slot < k - 1:
                    context_actions[b_idx, slot] = int(c_meta["action_token"])
            ctx_frame_ids.append(tuple(ctx_fids))

            tgt_fids = [""] * h
            n_avail = min(h, len(chain) - pos)
            for step_offset in range(n_avail):
                r_meta = meta_records[chain[pos + step_offset]]
                nxt_fid = str(r_meta["next_obs_frame_id"])
                nxt_frame = self._store.get_frame(nxt_fid)
                if nxt_frame.shape != self._obs_shape:
                    raise ValueError(
                        f"Mixed observation shape in rollout: expected {self._obs_shape}, got {nxt_frame.shape}"
                    )
                rollout_actions[b_idx, step_offset] = int(r_meta["action_token"])
                rep = int(r_meta.get("action_repeat", 1))
                if rep < 1:
                    raise ValueError(f"action_repeat must be >= 1, got {rep}")
                action_repeats[b_idx, step_offset] = rep
                target_obs[b_idx, step_offset] = nxt_frame
                valid_mask[b_idx, step_offset] = True
                terminated[b_idx, step_offset] = bool(r_meta["terminated"])
                truncated[b_idx, step_offset] = bool(r_meta["truncated"])
                step_ids[b_idx, step_offset] = int(r_meta["step_id"])
                tgt_fids[step_offset] = nxt_fid
            tgt_frame_ids.append(tuple(tgt_fids))

        return M3SequenceBatch(
            context_obs=torch.from_numpy(context_obs),
            context_actions=torch.from_numpy(context_actions),
            context_mask=torch.from_numpy(context_mask),
            rollout_actions=torch.from_numpy(rollout_actions),
            action_repeats=torch.from_numpy(action_repeats),
            target_obs=torch.from_numpy(target_obs),
            valid_mask=torch.from_numpy(valid_mask),
            terminated=torch.from_numpy(terminated),
            truncated=torch.from_numpy(truncated),
            episode_keys=tuple(ep_keys),
            step_ids=torch.from_numpy(step_ids),
            context_obs_frame_ids=tuple(ctx_frame_ids),
            target_obs_frame_ids=tuple(tgt_frame_ids),
            starting_state_ids=tuple(starting_sids),
            split_tag=self._split_tag,
            counterfactual_anchor_steps=tuple(cf_anchors),
        )

    @staticmethod
    def _resolve_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
        if rng is None:
            return np.random.default_rng()
        if isinstance(rng, np.random.Generator):
            return rng
        if isinstance(rng, (bool, np.bool_)) or not isinstance(rng, (int, np.integer)):
            raise TypeError(
                f"rng must be np.random.Generator, int, or None, got {type(rng).__name__}"
            )
        return np.random.default_rng(int(rng))

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator | int | None = None,
    ) -> M3SequenceBatch:
        """Sample a batch of causal context + rollout windows with replacement."""
        bsz = _validate_positive_int(batch_size, "batch_size", minimum=1)
        gen = self._resolve_rng(rng)
        chosen = gen.integers(0, len(self._samples), size=bsz)
        return self._build_batch([int(i) for i in chosen])

    def iter_batches(
        self,
        batch_size: int,
        rng: np.random.Generator | int | None = None,
        shuffle: bool = False,
    ) -> Iterator[M3SequenceBatch]:
        """Iterate over all anchor windows once in batches (deterministic when shuffle=False)."""
        bsz = _validate_positive_int(batch_size, "batch_size", minimum=1)
        if not isinstance(shuffle, bool):
            raise TypeError(f"shuffle must be a bool, got {type(shuffle).__name__}")
        order = np.arange(len(self._samples), dtype=np.int64)
        if shuffle:
            gen = self._resolve_rng(rng)
            gen.shuffle(order)
        for start in range(0, len(order), bsz):
            chunk = order[start : start + bsz]
            yield self._build_batch([int(i) for i in chunk])
