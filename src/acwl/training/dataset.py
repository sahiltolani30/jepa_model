"""Causal, non-crossing sequence dataset sampler over EpisodeReplayStore."""

from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from acwl.data.storage import EpisodeKey, EpisodeReplayStore, _validate_positive_int


@dataclass(frozen=True)
class M2SequenceBatch:
    """Batch of causal context windows and forward multi-step rollout targets."""

    context_obs: torch.Tensor
    context_actions: torch.Tensor
    context_mask: torch.Tensor
    rollout_actions: torch.Tensor
    target_obs: torch.Tensor
    valid_mask: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    episode_keys: tuple[EpisodeKey, ...]
    step_ids: torch.Tensor

    def __post_init__(self) -> None:
        if self.context_obs.ndim != 5 or self.context_obs.shape[-1] != 3:
            raise ValueError(
                f"context_obs must have shape [B, K, H_img, W_img, 3], got {tuple(self.context_obs.shape)}"
            )
        if self.context_obs.dtype != torch.uint8:
            raise TypeError(f"context_obs must have dtype uint8, got {self.context_obs.dtype}")
        bsz, ctx_len, h_img, w_img, _ = self.context_obs.shape
        if self.target_obs.ndim != 5 or self.target_obs.shape[0] != bsz or self.target_obs.shape[2:] != (h_img, w_img, 3):
            raise ValueError(
                f"target_obs must have shape [B, H, {h_img}, {w_img}, 3], got {tuple(self.target_obs.shape)}"
            )
        if self.target_obs.dtype != torch.uint8:
            raise TypeError(f"target_obs must have dtype uint8, got {self.target_obs.dtype}")
        horizon = self.target_obs.shape[1]

        expected_ctx_act_len = max(ctx_len - 1, 0)
        if self.context_actions.shape != (bsz, expected_ctx_act_len):
            raise ValueError(
                f"context_actions must have shape {(bsz, expected_ctx_act_len)}, "
                f"got {tuple(self.context_actions.shape)}"
            )
        if self.context_actions.dtype != torch.int64:
            raise TypeError(
                f"context_actions must have dtype int64, got {self.context_actions.dtype}"
            )
        if self.context_mask.shape != (bsz, ctx_len) or self.context_mask.dtype != torch.bool:
            raise ValueError(
                f"context_mask must be bool tensor of shape {(bsz, ctx_len)}, "
                f"got {tuple(self.context_mask.shape)} {self.context_mask.dtype}"
            )
        if self.rollout_actions.shape != (bsz, horizon) or self.rollout_actions.dtype != torch.int64:
            raise ValueError(
                f"rollout_actions must be int64 tensor of shape {(bsz, horizon)}, "
                f"got {tuple(self.rollout_actions.shape)} {self.rollout_actions.dtype}"
            )
        for name, tensor in (
            ("valid_mask", self.valid_mask),
            ("terminated", self.terminated),
            ("truncated", self.truncated),
        ):
            if tensor.shape != (bsz, horizon) or tensor.dtype != torch.bool:
                raise ValueError(
                    f"{name} must be bool tensor of shape {(bsz, horizon)}, "
                    f"got {tuple(tensor.shape)} {tensor.dtype}"
                )
        if self.step_ids.shape != (bsz, horizon) or self.step_ids.dtype != torch.int64:
            raise ValueError(
                f"step_ids must be int64 tensor of shape {(bsz, horizon)}, "
                f"got {tuple(self.step_ids.shape)} {self.step_ids.dtype}"
            )
        if len(self.episode_keys) != bsz:
            raise ValueError(
                f"episode_keys length ({len(self.episode_keys)}) must match batch size ({bsz})"
            )

    def to(self, device: torch.device | str) -> M2SequenceBatch:
        """Move all tensor fields of the batch to ``device``."""
        target_dev = torch.device(device)
        return M2SequenceBatch(
            context_obs=self.context_obs.to(target_dev),
            context_actions=self.context_actions.to(target_dev),
            context_mask=self.context_mask.to(target_dev),
            rollout_actions=self.rollout_actions.to(target_dev),
            target_obs=self.target_obs.to(target_dev),
            valid_mask=self.valid_mask.to(target_dev),
            terminated=self.terminated.to(target_dev),
            truncated=self.truncated.to(target_dev),
            episode_keys=self.episode_keys,
            step_ids=self.step_ids.to(target_dev),
        )


@dataclass(frozen=True)
class _AnchorRef:
    episode_key: EpisodeKey
    chain_idx: int
    pos: int


class ReplaySequenceSampler:
    """Lazy sequence sampler over EpisodeReplayStore contiguous chains.

    Respects canonical sorted ``EpisodeKey`` ordering, ``step_id`` continuity,
    ``next_obs_frame_id == obs_frame_id``, ``terminated``, ``truncated``, and
    uniform observation resolution without eagerly loading frames into RAM.
    """

    def __init__(
        self,
        store: EpisodeReplayStore,
        *,
        context_length: int,
        horizon: int,
        episode_keys: Collection[EpisodeKey] | None = None,
        exclude_episode_keys: Collection[EpisodeKey] | None = None,
        env_id: str | None = None,
        run_id: str | None = None,
    ) -> None:
        if not isinstance(store, EpisodeReplayStore):
            raise TypeError(f"store must be an EpisodeReplayStore, got {type(store).__name__}")
        self._store = store
        self._context_length = _validate_positive_int(context_length, "context_length", minimum=1)
        self._horizon = _validate_positive_int(horizon, "horizon", minimum=1)
        self._env_id = env_id
        self._run_id = run_id

        grouped = store._filtered_episode_chains(
            env_id=env_id,
            run_id=run_id,
            episode_keys=episode_keys,
            exclude_episode_keys=exclude_episode_keys,
        )
        if not grouped:
            raise ValueError("No valid transitions available for ReplaySequenceSampler")

        self._chains: list[list[int]] = []
        self._samples: list[_AnchorRef] = []
        all_indices: list[int] = []
        for ep_key, ep_chains in grouped:
            for chain in ep_chains:
                if not chain:
                    continue
                chain_idx = len(self._chains)
                self._chains.append(list(chain))
                all_indices.extend(chain)
                for pos in range(len(chain)):
                    self._samples.append(
                        _AnchorRef(episode_key=ep_key, chain_idx=chain_idx, pos=pos)
                    )

        if not self._samples:
            raise ValueError("No valid transitions available for ReplaySequenceSampler")

        store._assert_uniform_resolution(all_indices, context="ReplaySequenceSampler")
        first_meta = store._meta_records[all_indices[0]]
        self._obs_shape: tuple[int, int, int] = tuple(int(d) for d in first_meta["obs_shape"])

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
    def episode_keys(self) -> tuple[EpisodeKey, ...]:
        """Return canonical sorted unique EpisodeKeys covered by this sampler."""
        return tuple(sorted({ref.episode_key for ref in self._samples}))

    def __len__(self) -> int:
        return len(self._samples)

    def _build_batch(self, sample_indices: list[int]) -> M2SequenceBatch:
        bsz = len(sample_indices)
        k = self._context_length
        h = self._horizon
        h_img, w_img, channels = self._obs_shape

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

        meta_records = self._store._meta_records

        for b_idx, s_idx in enumerate(sample_indices):
            ref = self._samples[s_idx]
            chain = self._chains[ref.chain_idx]
            pos = ref.pos
            ep_keys.append(ref.episode_key)

            # Causal left-padded context [t - K + 1 .. t] strictly within the current chain.
            ctx_start = max(0, pos - k + 1)
            n_valid_ctx = pos - ctx_start + 1
            slot_offset = k - n_valid_ctx
            for offset in range(n_valid_ctx):
                c_pos = ctx_start + offset
                slot = slot_offset + offset
                c_meta = meta_records[chain[c_pos]]
                frame = self._store.get_frame(c_meta["obs_frame_id"])
                if frame.shape != self._obs_shape:
                    raise ValueError(
                        f"Mixed observation shape in context: expected {self._obs_shape}, got {frame.shape}"
                    )
                context_obs[b_idx, slot] = frame
                context_mask[b_idx, slot] = True
                if k > 1 and slot < k - 1:
                    context_actions[b_idx, slot] = int(c_meta["action_token"])

            # Forward right-padded rollout [t .. t + H - 1] strictly within the current chain.
            n_avail = min(h, len(chain) - pos)
            for step_offset in range(n_avail):
                r_meta = meta_records[chain[pos + step_offset]]
                nxt_frame = self._store.get_frame(r_meta["next_obs_frame_id"])
                if nxt_frame.shape != self._obs_shape:
                    raise ValueError(
                        f"Mixed observation shape in rollout: expected {self._obs_shape}, got {nxt_frame.shape}"
                    )
                rollout_actions[b_idx, step_offset] = int(r_meta["action_token"])
                target_obs[b_idx, step_offset] = nxt_frame
                valid_mask[b_idx, step_offset] = True
                terminated[b_idx, step_offset] = bool(r_meta["terminated"])
                truncated[b_idx, step_offset] = bool(r_meta["truncated"])
                step_ids[b_idx, step_offset] = int(r_meta["step_id"])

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

    @staticmethod
    def _resolve_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
        if rng is None:
            return np.random.default_rng()
        if isinstance(rng, np.random.Generator):
            return rng
        if isinstance(rng, (bool, np.bool_)) or not isinstance(rng, (int, np.integer)):
            raise TypeError(f"rng must be np.random.Generator, int, or None, got {type(rng).__name__}")
        return np.random.default_rng(int(rng))

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator | int | None = None,
    ) -> M2SequenceBatch:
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
    ) -> Iterator[M2SequenceBatch]:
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
