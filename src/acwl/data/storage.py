"""Sharded binary frame storage, safe persistence, and order-independent window sampling."""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import re
import shutil
import tempfile
import uuid
import zlib
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Literal, TypeVar

import numpy as np

from acwl.contracts.types import TransitionRecord
from acwl.contracts.validation import (
    PREPROCESSING_VERSION,
    SCHEMA_VERSION,
    build_transition_validator,
    load_transition_schema,
    validate_transition_metadata,
)

_RECORD_HAS_RUN_ID = any(f.name == "run_id" for f in fields(TransitionRecord))
_NPZ_SHARD_RE = re.compile(r"^shard_(\d+)\.npz$")
_BIN_SHARD_RE = re.compile(r"^shard_(\d+)\.bin$")

EpisodeKey = tuple[str, str, int]
_SplitItemT = TypeVar("_SplitItemT", int, EpisodeKey)
StorageFormat = Literal["packed_zlib", "mmap"]
SaveMode = Literal["error", "append", "overwrite"]
SamplingMode = Literal[
    "full_or_episode_start",
    "episode_uniform",
    "episode_uniform_all_starts",
    "uniform_transition",
]
_WindowCacheKey = tuple[
    int,
    str | None,
    str | None,
    tuple[int, int, int] | None,
    frozenset[int] | None,
    frozenset[int] | None,
    frozenset[EpisodeKey] | None,
    frozenset[EpisodeKey] | None,
]


def compute_frame_id(rgb: np.ndarray) -> str:
    """Compute a content-addressed identifier for a uint8 [H, W, 3] RGB frame."""
    hasher = hashlib.sha256()
    hasher.update(f"{rgb.shape}:{rgb.dtype}:".encode("ascii"))
    hasher.update(np.ascontiguousarray(rgb).tobytes())
    return f"sha256_{hasher.hexdigest()[:24]}"


def _validate_positive_int(value: int, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    ival = int(value)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}")
    return ival


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string")
    return run_id


def _normalize_episode_ids(
    values: Iterable[int] | None,
    name: str,
) -> frozenset[int] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes, bool, int, np.integer, np.bool_)):
        raise TypeError(f"{name} must be an iterable of integers, got {type(values).__name__}")
    normalized: set[int] = set()
    for item in values:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise TypeError(
                f"{name} elements must be integers, got {type(item).__name__}"
            )
        normalized.add(int(item))
    return frozenset(normalized)


def _normalize_episode_keys(
    values: Iterable[EpisodeKey] | None,
    name: str,
) -> frozenset[EpisodeKey] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes, bool, int, np.integer, np.bool_)):
        raise TypeError(
            f"{name} must be an iterable of (env_id, run_id, episode_id) tuples, "
            f"got {type(values).__name__}"
        )
    normalized: set[EpisodeKey] = set()
    for item in values:
        if not isinstance(item, tuple) or len(item) != 3:
            raise TypeError(
                f"{name} elements must be (env_id, run_id, episode_id) tuples, "
                f"got {type(item).__name__}"
            )
        ep_env_id, ep_run_id, ep_id = item
        if not isinstance(ep_env_id, str) or not isinstance(ep_run_id, str):
            raise TypeError(
                f"{name} elements must have (str, str, int) types, "
                f"got ({type(ep_env_id).__name__}, {type(ep_run_id).__name__}, {type(ep_id).__name__})"
            )
        if isinstance(ep_id, (bool, np.bool_)) or not isinstance(
            ep_id, (int, np.integer)
        ):
            raise TypeError(
                f"{name} episode_id must be an integer, got {type(ep_id).__name__}"
            )
        normalized.add((ep_env_id, ep_run_id, int(ep_id)))
    return frozenset(normalized)


def _validate_split_params(val_fraction: float, seed: int) -> tuple[float, int]:
    if isinstance(val_fraction, (bool, np.bool_)) or not isinstance(
        val_fraction, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            f"val_fraction must be a float, got {type(val_fraction).__name__}"
        )
    vf = float(val_fraction)
    if not math.isfinite(vf) or vf < 0.0 or vf > 1.0:
        raise ValueError(f"val_fraction must be in [0.0, 1.0], got {val_fraction!r}")
    resolved_seed = _validate_positive_int(seed, "seed", minimum=0)
    return vf, resolved_seed


def _split_sorted_sequence(
    items: Sequence[_SplitItemT],
    *,
    val_fraction: float,
    seed: int,
) -> tuple[tuple[_SplitItemT, ...], tuple[_SplitItemT, ...]]:
    vf, resolved_seed = _validate_split_params(val_fraction, seed)
    n = len(items)
    if n == 0:
        return (), ()
    if vf == 0.0:
        return tuple(items), ()
    if vf == 1.0:
        return (), tuple(items)
    n_val = 0 if n == 1 else min(n - 1, max(1, int(round(n * vf))))

    rng = np.random.default_rng(resolved_seed)
    perm = rng.permutation(n)
    shuffled = [items[int(i)] for i in perm]
    val_items = tuple(sorted(shuffled[:n_val]))
    train_items = tuple(sorted(shuffled[n_val:]))
    return train_items, val_items


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr)
    out.setflags(write=False)
    return out


def _atomic_write_via_temp(
    target_path: Path,
    writer: Callable[[BinaryIO], None],
) -> None:
    """Write atomically to ``target_path`` via temp file + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(target_path: Path, text: str) -> None:
    encoded = text.encode("utf-8")
    _atomic_write_via_temp(target_path, lambda h: h.write(encoded))


@dataclass(frozen=True)
class MaskedWindow:
    """Right-padded single-episode transition window preserving full training metadata."""

    obs_rgb: np.ndarray
    next_obs_rgb: np.ndarray
    action_tokens: np.ndarray
    action_repeats: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    valid_mask: np.ndarray
    length: int
    env_id: str
    run_id: str
    episode_id: int
    step_ids: np.ndarray
    goal: str | None
    goals: tuple[str | None, ...]


@dataclass(frozen=True)
class MaskedWindowBatch:
    """Batch of right-padded single-episode transition windows with training metadata."""

    obs_rgb: np.ndarray
    next_obs_rgb: np.ndarray
    action_tokens: np.ndarray
    action_repeats: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    valid_mask: np.ndarray
    lengths: np.ndarray
    env_ids: tuple[str, ...]
    run_ids: tuple[str, ...]
    episode_ids: np.ndarray
    step_ids: np.ndarray
    goals: tuple[str | None, ...]
    step_goals: tuple[tuple[str | None, ...], ...]


class EpisodeReplayStore:
    """Replay storage pairing sharded binary RGB frames with schema-validated JSONL metadata.

    Supports two scalable binary shard layouts under ``frames/``:
    - ``packed_zlib`` (default): offset-indexed zlib-compressed binary frame records
      (``shard_XXXXX.bin``) enabling O(1) single-frame reads without parsing a ZIP archive.
    - ``mmap``: offset-indexed uncompressed binary shards (``shard_XXXXX.bin``) read
      via cached ``mmap.mmap`` mappings for zero-decompression random sampling.

    Retains read-only fallback compatibility for legacy ``shard_XXXXX.npz`` and
    single-file ``frames.npz`` archives.
    """

    def __init__(
        self,
        root_dir: str | Path,
        *,
        schema_path: Path | None = None,
        shard_size: int = 256,
        max_cached_frames: int = 512,
        max_open_shards: int = 16,
        storage_format: StorageFormat = "packed_zlib",
    ) -> None:
        if storage_format not in ("packed_zlib", "mmap"):
            raise ValueError(
                f"storage_format must be 'packed_zlib' or 'mmap', got {storage_format!r}"
            )
        self._root_dir = Path(root_dir)
        self._schema_path: Path | None = Path(schema_path) if schema_path is not None else None
        self._schema = load_transition_schema(self._schema_path)
        self._validator = build_transition_validator(self._schema)
        self._shard_size = _validate_positive_int(shard_size, "shard_size", minimum=1)
        self._max_cached_frames = _validate_positive_int(
            max_cached_frames, "max_cached_frames", minimum=0
        )
        self._max_open_shards = _validate_positive_int(
            max_open_shards, "max_open_shards", minimum=1
        )
        self._storage_format: StorageFormat = storage_format

        # Lightweight transition metadata kept separate from pixel arrays.
        self._meta_records: list[dict[str, Any]] = []
        self._seen_keys: set[tuple[str, str, int, int]] = set()
        self._persisted_record_count: int = 0
        self._loaded_from_disk: bool = False
        self._saved_by_instance: bool = False

        # Order-independent logical episode & contiguity index.
        self._episodes: dict[tuple[str, str, int], list[int]] = {}
        self._next_in_episode: dict[int, int] = {}
        self._episode_chains: dict[tuple[str, str, int], list[list[int]]] = {}
        self._dirty_episodes: set[tuple[str, str, int]] = set()

        # Frame index & bounded LRU caches.
        # Entry formats in _frame_index:
        # - Legacy NPZ shard: str ("shard_00000.npz")
        # - Packed/mmap binary shard: dict with shard, offset, nbytes, shape, dtype, codec
        self._frame_index: dict[str, str | dict[str, Any]] = {}
        self._pending_frames: dict[str, np.ndarray] = {}
        self._frame_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._open_bin_handles: OrderedDict[Path, tuple[BinaryIO, mmap.mmap | None]] = (
            OrderedDict()
        )

        # Legacy single-file frames.npz read fallback state.
        self._legacy_frames_mode: bool = False
        self._legacy_frame_keys: set[str] = set()

        # Cached valid start indices keyed by
        # (window_size, env_id, run_id, obs_shape, episode_ids, exclude_episode_ids,
        #  episode_keys, exclude_episode_keys).
        self._window_cache: dict[_WindowCacheKey, tuple[int, ...]] = {}
        self._window_set_cache: dict[_WindowCacheKey, frozenset[int]] = {}

    def close(self) -> None:
        """Close any cached binary shard file handles and memory mappings."""
        while self._open_bin_handles:
            _, (handle, mm) = self._open_bin_handles.popitem(last=False)
            if mm is not None:
                mm.close()
            handle.close()

    def __enter__(self) -> EpisodeReplayStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def root_dir(self) -> Path:
        return self._root_dir

    @property
    def transitions_path(self) -> Path:
        return self._root_dir / "transitions.jsonl"

    @property
    def frames_path(self) -> Path:
        """Legacy single-file frames archive path (retained for read fallback)."""
        return self._root_dir / "frames.npz"

    @property
    def frames_dir(self) -> Path:
        return self._root_dir / "frames"

    @property
    def frames_index_path(self) -> Path:
        return self.frames_dir / "index.json"

    @property
    def backups_dir(self) -> Path:
        return self._root_dir / "backups"

    @property
    def shard_size(self) -> int:
        return self._shard_size

    @property
    def max_cached_frames(self) -> int:
        return self._max_cached_frames

    @property
    def storage_format(self) -> StorageFormat:
        return self._storage_format

    @property
    def cached_frame_count(self) -> int:
        return len(self._frame_cache)

    def __len__(self) -> int:
        return len(self._meta_records)

    @property
    def metadata_records(self) -> tuple[dict[str, Any], ...]:
        """Return shallow copies of stored transition metadata without loading frames."""
        return tuple(dict(meta) for meta in self._meta_records)

    @property
    def records(self) -> tuple[TransitionRecord, ...]:
        """Materialize all transition records (convenience for small stores; use iter_transitions for training)."""
        return tuple(self.iter_transitions())

    def iter_transitions(
        self,
        *,
        env_id: str | None = None,
        run_id: str | None = None,
        episode_ids: Iterable[int] | None = None,
        exclude_episode_ids: Iterable[int] | None = None,
        episode_keys: Iterable[EpisodeKey] | None = None,
        exclude_episode_keys: Iterable[EpisodeKey] | None = None,
    ) -> Iterator[TransitionRecord]:
        """Stream TransitionRecords one at a time without materializing the full dataset in RAM."""
        include_set = _normalize_episode_ids(episode_ids, "episode_ids")
        exclude_set = _normalize_episode_ids(exclude_episode_ids, "exclude_episode_ids")
        include_keys = _normalize_episode_keys(episode_keys, "episode_keys")
        exclude_keys = _normalize_episode_keys(exclude_episode_keys, "exclude_episode_keys")

        def _iter() -> Iterator[TransitionRecord]:
            for meta in self._meta_records:
                if env_id is not None and meta["env_id"] != env_id:
                    continue
                if run_id is not None and meta["run_id"] != run_id:
                    continue
                ep_id = int(meta["episode_id"])
                if include_set is not None and ep_id not in include_set:
                    continue
                if exclude_set is not None and ep_id in exclude_set:
                    continue
                stream_key: EpisodeKey = (str(meta["env_id"]), str(meta["run_id"]), ep_id)
                if include_keys is not None and stream_key not in include_keys:
                    continue
                if exclude_keys is not None and stream_key in exclude_keys:
                    continue
                yield self._build_record_from_meta(meta)

        return _iter()

    def _invalidate_window_cache(self) -> None:
        self._window_cache.clear()
        self._window_set_cache.clear()

    def _cache_put(self, frame_id: str, arr: np.ndarray) -> None:
        if self._max_cached_frames == 0:
            return
        if frame_id in self._frame_cache:
            self._frame_cache.move_to_end(frame_id)
            self._frame_cache[frame_id] = arr
            return
        self._frame_cache[frame_id] = arr
        while len(self._frame_cache) > self._max_cached_frames:
            self._frame_cache.popitem(last=False)

    def _get_bin_reader(
        self,
        shard_path: Path,
        *,
        use_mmap: bool,
    ) -> tuple[BinaryIO, mmap.mmap | None]:
        if shard_path in self._open_bin_handles:
            handle, mm = self._open_bin_handles[shard_path]
            if use_mmap and mm is None:
                mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
                self._open_bin_handles[shard_path] = (handle, mm)
            self._open_bin_handles.move_to_end(shard_path)
            return handle, mm

        handle = shard_path.open("rb")
        mm: mmap.mmap | None = None
        if use_mmap:
            file_size = shard_path.stat().st_size
            if file_size > 0:
                mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        self._open_bin_handles[shard_path] = (handle, mm)
        while len(self._open_bin_handles) > self._max_open_shards:
            _, (old_handle, old_mm) = self._open_bin_handles.popitem(last=False)
            if old_mm is not None:
                old_mm.close()
            old_handle.close()
        return handle, mm

    def get_frame(self, frame_id: str) -> np.ndarray:
        """Return a read-only uint8 RGB frame by frame_id using the bounded LRU cache."""
        if frame_id in self._frame_cache:
            self._frame_cache.move_to_end(frame_id)
            return self._frame_cache[frame_id]

        if frame_id in self._pending_frames:
            arr = self._pending_frames[frame_id]
            self._cache_put(frame_id, arr)
            return arr

        entry = self._frame_index.get(frame_id)
        if isinstance(entry, dict):
            shard_path = self.frames_dir / str(entry["shard"])
            offset = int(entry["offset"])
            nbytes = int(entry["nbytes"])
            shape = tuple(int(dim) for dim in entry["shape"])
            dtype = np.dtype(str(entry["dtype"]))
            codec = str(entry.get("codec", "packed_zlib"))

            if codec == "mmap":
                handle, mm = self._get_bin_reader(shard_path, use_mmap=True)
                if mm is not None:
                    raw_view = np.frombuffer(
                        mm, dtype=dtype, count=int(np.prod(shape)), offset=offset
                    ).reshape(shape)
                    # Copy out of mmap so callers and caches never pin exported mmap pointers.
                    arr = _freeze_array(np.array(raw_view, copy=True))
                else:
                    handle.seek(offset)
                    raw_bytes = handle.read(nbytes)
                    arr = _freeze_array(
                        np.frombuffer(raw_bytes, dtype=dtype).reshape(shape)
                    )
            elif codec == "packed_zlib":
                handle, _ = self._get_bin_reader(shard_path, use_mmap=False)
                handle.seek(offset)
                compressed = handle.read(nbytes)
                if len(compressed) != nbytes:
                    raise EOFError(
                        f"Truncated frame {frame_id!r} in {shard_path}: "
                        f"expected {nbytes} bytes, read {len(compressed)}"
                    )
                raw_bytes = zlib.decompress(compressed)
                arr = _freeze_array(
                    np.frombuffer(raw_bytes, dtype=dtype).reshape(shape)
                )
            else:
                raise ValueError(f"Unsupported frame codec {codec!r} for {frame_id!r}")

            self._cache_put(frame_id, arr)
            return arr

        if isinstance(entry, str):
            shard_path = self.frames_dir / entry
            with np.load(shard_path, allow_pickle=False) as archive:
                if frame_id not in archive.files:
                    raise KeyError(
                        f"Frame {frame_id!r} missing from shard {shard_path}"
                    )
                arr = _freeze_array(archive[frame_id])
            self._cache_put(frame_id, arr)
            return arr

        if self._legacy_frames_mode and self.frames_path.exists():
            with np.load(self.frames_path, allow_pickle=False) as archive:
                if frame_id not in archive.files:
                    raise KeyError(
                        f"Frame {frame_id!r} missing from legacy archive {self.frames_path}"
                    )
                arr = _freeze_array(archive[frame_id])
            self._cache_put(frame_id, arr)
            return arr

        raise KeyError(f"Unknown frame_id: {frame_id}")

    def _build_record_from_meta(self, meta: dict[str, Any]) -> TransitionRecord:
        obs_rgb = self.get_frame(meta["obs_frame_id"])
        next_obs_rgb = self.get_frame(meta["next_obs_frame_id"])
        expected_shape = tuple(int(d) for d in meta["obs_shape"])
        if obs_rgb.shape != expected_shape or next_obs_rgb.shape != expected_shape:
            raise ValueError(
                f"Frame shape mismatch for transition ({meta['env_id']}, {meta['run_id']}, "
                f"{meta['episode_id']}, {meta['step_id']}): metadata expects {expected_shape}, "
                f"got obs={obs_rgb.shape}, next_obs={next_obs_rgb.shape}"
            )
        kwargs: dict[str, Any] = {
            "schema_version": meta["schema_version"],
            "preprocessing_version": meta["preprocessing_version"],
            "env_id": meta["env_id"],
            "episode_id": meta["episode_id"],
            "step_id": meta["step_id"],
            "seed": meta["seed"],
            "obs_rgb": obs_rgb,
            "next_obs_rgb": next_obs_rgb,
            "obs_frame_id": meta["obs_frame_id"],
            "next_obs_frame_id": meta["next_obs_frame_id"],
            "action_native": meta["action_native"],
            "action_token": meta["action_token"],
            "action_repeat": meta["action_repeat"],
            "reward": meta["reward"],
            "terminated": meta["terminated"],
            "truncated": meta["truncated"],
            "goal": meta["goal"],
        }
        if _RECORD_HAS_RUN_ID:
            kwargs["run_id"] = meta["run_id"]
        return TransitionRecord(**kwargs)

    def get_transition(self, idx: int) -> TransitionRecord:
        """Materialize a single TransitionRecord by index."""
        meta = self._meta_records[idx]
        return self._build_record_from_meta(meta)

    @staticmethod
    def _is_contiguous_pair(cur: dict[str, Any], nxt: dict[str, Any]) -> bool:
        return (
            cur["env_id"] == nxt["env_id"]
            and cur["run_id"] == nxt["run_id"]
            and cur["episode_id"] == nxt["episode_id"]
            and nxt["step_id"] == cur["step_id"] + 1
            and not cur["terminated"]
            and not cur["truncated"]
            and cur["next_obs_frame_id"] == nxt["obs_frame_id"]
        )

    def _register_record_index(self, rec_idx: int, meta: dict[str, Any]) -> None:
        stream_key = (meta["env_id"], meta["run_id"], int(meta["episode_id"]))
        ep_indices = self._episodes.setdefault(stream_key, [])
        if not ep_indices or meta["step_id"] > self._meta_records[ep_indices[-1]]["step_id"]:
            if ep_indices:
                prev_idx = ep_indices[-1]
                if self._is_contiguous_pair(self._meta_records[prev_idx], meta):
                    self._next_in_episode[prev_idx] = rec_idx
                    chains = self._episode_chains[stream_key]
                    chains[-1].append(rec_idx)
                else:
                    self._episode_chains[stream_key].append([rec_idx])
            else:
                self._episode_chains[stream_key] = [[rec_idx]]
            ep_indices.append(rec_idx)
        else:
            # Out-of-order insertion inside this episode: mark for relinking.
            ep_indices.append(rec_idx)
            self._dirty_episodes.add(stream_key)

    def _ensure_episode_links_clean(self) -> None:
        if not self._dirty_episodes:
            return
        for stream_key in list(self._dirty_episodes):
            ep_indices = self._episodes[stream_key]
            for idx in ep_indices:
                self._next_in_episode.pop(idx, None)
            ep_indices.sort(key=lambda i: self._meta_records[i]["step_id"])
            chains: list[list[int]] = []
            for pos, idx in enumerate(ep_indices):
                if pos == 0:
                    chains.append([idx])
                    continue
                prev_idx = ep_indices[pos - 1]
                if self._is_contiguous_pair(
                    self._meta_records[prev_idx], self._meta_records[idx]
                ):
                    self._next_in_episode[prev_idx] = idx
                    chains[-1].append(idx)
                else:
                    chains.append([idx])
            self._episode_chains[stream_key] = chains
        self._dirty_episodes.clear()

    def add_transition(
        self,
        *,
        env_id: str,
        episode_id: int,
        step_id: int,
        seed: int | None,
        obs_rgb: np.ndarray,
        next_obs_rgb: np.ndarray,
        action_native: int | np.integer | list[Any] | np.ndarray,
        action_token: int,
        action_repeat: int,
        reward: float,
        terminated: bool,
        truncated: bool,
        goal: str | None = None,
        run_id: str = "default",
    ) -> TransitionRecord:
        """Validate, deduplicate RGB frames, enforce key uniqueness, and append transition."""
        resolved_run_id = _validate_run_id(run_id)
        obs_frame_id = compute_frame_id(obs_rgb)
        next_obs_frame_id = compute_frame_id(next_obs_rgb)

        kwargs: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "env_id": env_id,
            "episode_id": episode_id,
            "step_id": step_id,
            "seed": seed,
            "obs_rgb": obs_rgb,
            "next_obs_rgb": next_obs_rgb,
            "obs_frame_id": obs_frame_id,
            "next_obs_frame_id": next_obs_frame_id,
            "action_native": action_native,
            "action_token": action_token,
            "action_repeat": action_repeat,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "goal": goal,
        }
        if _RECORD_HAS_RUN_ID:
            kwargs["run_id"] = resolved_run_id

        record = TransitionRecord(**kwargs)
        meta = record.metadata_dict()
        if "run_id" not in meta:
            meta["run_id"] = resolved_run_id
        validate_transition_metadata(meta, validator=self._validator)

        collision_key = (
            meta["env_id"],
            meta["run_id"],
            meta["episode_id"],
            meta["step_id"],
        )
        if collision_key in self._seen_keys:
            raise ValueError(
                f"Duplicate transition key (env_id={meta['env_id']!r}, "
                f"run_id={meta['run_id']!r}, episode_id={meta['episode_id']}, "
                f"step_id={meta['step_id']})"
            )

        self._seen_keys.add(collision_key)
        if (
            obs_frame_id not in self._frame_index
            and obs_frame_id not in self._pending_frames
            and obs_frame_id not in self._legacy_frame_keys
        ):
            self._pending_frames[obs_frame_id] = record.obs_rgb
        if (
            next_obs_frame_id not in self._frame_index
            and next_obs_frame_id not in self._pending_frames
            and next_obs_frame_id not in self._legacy_frame_keys
        ):
            self._pending_frames[next_obs_frame_id] = record.next_obs_rgb

        rec_idx = len(self._meta_records)
        self._meta_records.append(meta)
        self._register_record_index(rec_idx, meta)
        self._invalidate_window_cache()
        return record

    def _existing_artifacts_on_disk(self) -> bool:
        if self.transitions_path.exists() or self.frames_index_path.exists() or self.frames_path.exists():
            return True
        if self.frames_dir.exists():
            for path in self.frames_dir.iterdir():
                if _NPZ_SHARD_RE.match(path.name) or _BIN_SHARD_RE.match(path.name):
                    return True
        return False

    def _has_committed_store_on_disk(self) -> bool:
        return (
            self.transitions_path.exists()
            or self.frames_index_path.exists()
            or self.frames_path.exists()
        )

    def cleanup_staging(self) -> list[Path]:
        """Remove stale ``.staging_*`` and ``.rollback_*`` directories under ``root_dir``."""
        removed: list[Path] = []
        if not self._root_dir.exists():
            return removed
        for entry in self._root_dir.iterdir():
            if entry.name.startswith((".staging_", ".rollback_")):
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
                removed.append(entry)
        return removed

    def _cleanup_orphaned_shards(self) -> None:
        if not self.frames_dir.exists():
            return
        for path in self.frames_dir.iterdir():
            if _NPZ_SHARD_RE.match(path.name) or _BIN_SHARD_RE.match(path.name):
                path.unlink(missing_ok=True)
        try:
            self.frames_dir.rmdir()
        except OSError:
            pass

    def create_backup(self, *, label: str = "backup") -> Path | None:
        """Create a timestamped backup copy of existing replay data before migration/overwrite."""
        if not self._existing_artifacts_on_disk():
            return None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = self.backups_dir / f"{label}_{stamp}_{uuid.uuid4().hex[:8]}"
        backup_path.mkdir(parents=True, exist_ok=True)
        if self.transitions_path.exists():
            shutil.copy2(self.transitions_path, backup_path / "transitions.jsonl")
        if self.frames_path.exists():
            shutil.copy2(self.frames_path, backup_path / "frames.npz")
        if self.frames_dir.exists():
            shutil.copytree(self.frames_dir, backup_path / "frames")
        return backup_path

    def _next_shard_index(self) -> int:
        max_idx = -1
        for entry in self._frame_index.values():
            shard_name = str(entry["shard"]) if isinstance(entry, dict) else str(entry)
            for pattern in (_NPZ_SHARD_RE, _BIN_SHARD_RE):
                match = pattern.match(shard_name)
                if match:
                    max_idx = max(max_idx, int(match.group(1)))
        if self.frames_dir.exists():
            for path in self.frames_dir.iterdir():
                for pattern in (_NPZ_SHARD_RE, _BIN_SHARD_RE):
                    match = pattern.match(path.name)
                    if match:
                        max_idx = max(max_idx, int(match.group(1)))
        return max_idx + 1

    def _write_binary_shard(
        self,
        shard_name: str,
        chunk: list[tuple[str, np.ndarray]],
        *,
        frames_dir: Path | None = None,
    ) -> dict[str, dict[str, Any]]:
        target_dir = frames_dir if frames_dir is not None else self.frames_dir
        shard_path = target_dir / shard_name
        entries: dict[str, dict[str, Any]] = {}
        codec = self._storage_format

        def _write(handle: BinaryIO) -> None:
            offset = 0
            for fid, arr in chunk:
                contig = np.ascontiguousarray(arr)
                raw_bytes = contig.tobytes()
                payload = (
                    zlib.compress(raw_bytes, level=1)
                    if codec == "packed_zlib"
                    else raw_bytes
                )
                handle.write(payload)
                entries[fid] = {
                    "shard": shard_name,
                    "offset": offset,
                    "nbytes": len(payload),
                    "shape": list(contig.shape),
                    "dtype": str(contig.dtype),
                    "codec": codec,
                }
                offset += len(payload)

        _atomic_write_via_temp(shard_path, _write)
        return entries

    def _merge_disk_state_for_append(self, *, backup: bool = True) -> None:
        """Load existing persisted state from disk and merge new pending records safely."""
        existing = EpisodeReplayStore.load(
            self._root_dir,
            schema_path=self._schema_path,
            shard_size=self._shard_size,
            max_cached_frames=self._max_cached_frames,
            max_open_shards=self._max_open_shards,
            storage_format=self._storage_format,
        )
        try:
            overlap = existing._seen_keys & self._seen_keys
            if overlap:
                sample = next(iter(overlap))
                raise ValueError(
                    f"Cannot append to existing replay store at {self._root_dir}: "
                    f"duplicate transition key {sample}"
                )

            legacy_frames: dict[str, np.ndarray] = {}
            if existing._legacy_frames_mode:
                if backup:
                    existing.create_backup(label="legacy_migration")
                legacy_frames = existing._collect_legacy_frames()

            merged_meta = list(existing._meta_records) + list(self._meta_records)
            merged_seen = set(existing._seen_keys) | set(self._seen_keys)
            merged_index = dict(existing._frame_index)
            merged_pending = dict(existing._pending_frames)
            for fid, arr in legacy_frames.items():
                if fid not in merged_index and fid not in merged_pending:
                    merged_pending[fid] = arr
            for fid, arr in self._pending_frames.items():
                if fid not in merged_index and fid not in merged_pending:
                    merged_pending[fid] = arr

            self._meta_records = merged_meta
            self._seen_keys = merged_seen
            self._frame_index = merged_index
            self._pending_frames = merged_pending
            self._persisted_record_count = existing._persisted_record_count
            self._loaded_from_disk = True

            # Rebuild logical episode index cleanly from merged metadata.
            self._episodes.clear()
            self._next_in_episode.clear()
            self._episode_chains.clear()
            self._dirty_episodes.clear()
            for idx, meta in enumerate(self._meta_records):
                self._register_record_index(idx, meta)
            self._ensure_episode_links_clean()
            self._invalidate_window_cache()
        finally:
            existing.close()

    def _write_transitions_file(
        self, target_path: Path, metas: list[dict[str, Any]]
    ) -> None:
        def _write(handle: BinaryIO) -> None:
            for meta in metas:
                validate_transition_metadata(meta, validator=self._validator)
                handle.write((json.dumps(meta, sort_keys=True) + "\n").encode("utf-8"))

        _atomic_write_via_temp(target_path, _write)

    def _collect_legacy_frames(self) -> dict[str, np.ndarray]:
        legacy_frames: dict[str, np.ndarray] = {}
        if self._legacy_frames_mode and self.frames_path.exists():
            with np.load(self.frames_path, allow_pickle=False) as archive:
                for key in archive.files:
                    if key not in self._frame_index and key not in self._pending_frames:
                        legacy_frames[key] = _freeze_array(archive[key])
        return legacy_frames

    def _save_overwrite(self, *, backup: bool) -> tuple[Path, Path]:
        needed_fids: list[str] = []
        seen_fids: set[str] = set()
        for meta in self._meta_records:
            for fid in (str(meta["obs_frame_id"]), str(meta["next_obs_frame_id"])):
                if fid not in seen_fids:
                    seen_fids.add(fid)
                    needed_fids.append(fid)

        frames_to_stage: dict[str, np.ndarray] = {}
        for fid in needed_fids:
            if fid in self._pending_frames:
                frames_to_stage[fid] = self._pending_frames[fid]
            else:
                frames_to_stage[fid] = self.get_frame(fid)

        self._root_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = self._root_dir / f".staging_{uuid.uuid4().hex}"
        staged_frames_dir = staging_dir / "frames"
        staged_transitions_path = staging_dir / "transitions.jsonl"
        staged_frame_index: dict[str, Any] = {}

        archive_dir: Path | None = None
        moved_to_archive: list[tuple[Path, Path]] = []
        swapped_frames = False
        swapped_transitions = False

        try:
            staged_frames_dir.mkdir(parents=True, exist_ok=False)
            if frames_to_stage:
                pending_items = list(frames_to_stage.items())
                next_idx = 0
                for offset in range(0, len(pending_items), self._shard_size):
                    chunk = pending_items[offset : offset + self._shard_size]
                    shard_name = f"shard_{next_idx:05d}.bin"
                    entries = self._write_binary_shard(
                        shard_name, chunk, frames_dir=staged_frames_dir
                    )
                    staged_frame_index.update(entries)
                    next_idx += 1

            _atomic_write_text(
                staged_frames_dir / "index.json",
                json.dumps(staged_frame_index, indent=2, sort_keys=True),
            )

            self._write_transitions_file(staged_transitions_path, self._meta_records)

            # Staging succeeded and is fsynced; swap atomically with rollback protection.
            self.close()
            live_candidates = (
                self.transitions_path,
                self.frames_path,
                self.frames_dir,
            )
            if any(path.exists() for path in live_candidates):
                if backup:
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                    archive_dir = self.backups_dir / f"overwrite_{stamp}_{uuid.uuid4().hex[:8]}"
                else:
                    archive_dir = self._root_dir / f".rollback_{uuid.uuid4().hex}"
                archive_dir.mkdir(parents=True, exist_ok=True)
                for live_path in live_candidates:
                    if live_path.exists():
                        archived_path = archive_dir / live_path.name
                        os.replace(live_path, archived_path)
                        moved_to_archive.append((live_path, archived_path))

            os.replace(staged_frames_dir, self.frames_dir)
            swapped_frames = True
            os.replace(staged_transitions_path, self.transitions_path)
            swapped_transitions = True

            self._frame_index = staged_frame_index
            self._pending_frames.clear()
            self._persisted_record_count = len(self._meta_records)
            self._legacy_frames_mode = False
            self._legacy_frame_keys.clear()
            self._saved_by_instance = True

            if not backup and archive_dir is not None:
                shutil.rmtree(archive_dir, ignore_errors=True)
        except Exception:
            if swapped_transitions and self.transitions_path.exists():
                try:
                    os.rename(self.transitions_path, staged_transitions_path)
                except OSError:
                    pass
            if swapped_frames and self.frames_dir.exists():
                try:
                    os.rename(self.frames_dir, staged_frames_dir)
                except OSError:
                    pass
            for live_path, archived_path in reversed(moved_to_archive):
                if archived_path.exists() and not live_path.exists():
                    try:
                        os.rename(archived_path, live_path)
                    except OSError:
                        pass
            if archive_dir is not None and archive_dir.exists():
                try:
                    archive_dir.rmdir()
                except OSError:
                    pass
                if archive_dir.parent == self.backups_dir:
                    try:
                        self.backups_dir.rmdir()
                    except OSError:
                        pass
            raise
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

        return self.transitions_path, self.frames_index_path

    def save(
        self,
        *,
        mode: SaveMode = "error",
        backup: bool = True,
    ) -> tuple[Path, Path]:
        """Persist shards and metadata atomically with explicit append/overwrite safety.

        Parameters
        ----------
        mode:
            Controls behavior when ``root_dir`` already contains persisted replay data
            and this instance did not originate from ``load()`` / a prior ``save()``:
            - ``"error"`` (default): raise ``FileExistsError`` instead of silently overwriting.
            - ``"append"``: safely load/validate existing keys and append only new data.
            - ``"overwrite"``: stage full replacement under ``.staging_*`` first, then
              atomically swap with optional timestamped backup under ``backups/``.
              Also safely resets an uncommitted directory left behind if an external
              ``SIGKILL`` interrupted an initial ``save()`` between writing
              ``frames/index.json`` and ``transitions.jsonl`` (whereas default
              ``mode="error"`` raises ``FileExistsError`` so partial state is never
              silently discarded).
        backup:
            When ``True`` (default), create a timestamped backup under ``backups/`` before
            ``overwrite`` or legacy ``frames.npz`` migration.
        """
        if mode not in ("error", "append", "overwrite"):
            raise ValueError(
                f"save mode must be 'error', 'append', or 'overwrite', got {mode!r}"
            )
        if not isinstance(backup, bool):
            raise TypeError(f"backup must be a bool, got {type(backup).__name__}")

        self.cleanup_staging()

        if mode == "overwrite":
            return self._save_overwrite(backup=backup)

        disk_committed = self._has_committed_store_on_disk()
        is_owner_of_disk = self._loaded_from_disk or self._saved_by_instance

        if disk_committed and not is_owner_of_disk:
            if mode == "error":
                raise FileExistsError(
                    f"Replay store already exists at {self._root_dir}. "
                    "Use EpisodeReplayStore.load(...) first, or pass mode='append' or mode='overwrite'."
                )
            if mode == "append":
                self._merge_disk_state_for_append(backup=backup)
        elif not disk_committed and not is_owner_of_disk:
            # Recover cleanly from an incomplete prior initial write that left only orphaned shards.
            self._cleanup_orphaned_shards()

        legacy_frames = self._collect_legacy_frames()
        if self._legacy_frames_mode and backup:
            self.create_backup(label="legacy_migration")

        frames_to_write: dict[str, np.ndarray] = dict(self._pending_frames)
        for fid, arr in legacy_frames.items():
            if fid not in frames_to_write:
                frames_to_write[fid] = arr

        frames_dir_existed = self.frames_dir.exists()
        prev_index_bytes: bytes | None = (
            self.frames_index_path.read_bytes()
            if self.frames_index_path.exists()
            else None
        )
        index_written = False
        created_shard_paths: list[Path] = []
        new_frame_entries: dict[str, dict[str, Any]] = {}
        merged_frame_index = dict(self._frame_index)

        try:
            self._root_dir.mkdir(parents=True, exist_ok=True)
            self.frames_dir.mkdir(parents=True, exist_ok=True)

            if frames_to_write:
                pending_items = list(frames_to_write.items())
                next_idx = self._next_shard_index()
                for offset in range(0, len(pending_items), self._shard_size):
                    chunk = pending_items[offset : offset + self._shard_size]
                    shard_name = f"shard_{next_idx:05d}.bin"
                    shard_path = self.frames_dir / shard_name
                    entries = self._write_binary_shard(shard_name, chunk)
                    created_shard_paths.append(shard_path)
                    new_frame_entries.update(entries)
                    next_idx += 1
                merged_frame_index.update(new_frame_entries)

            if new_frame_entries or not self.frames_index_path.exists():
                _atomic_write_text(
                    self.frames_index_path,
                    json.dumps(merged_frame_index, indent=2, sort_keys=True),
                )
                index_written = True

            if self._persisted_record_count == 0 or not self.transitions_path.exists():
                self._write_transitions_file(self.transitions_path, self._meta_records)
            elif len(self._meta_records) > self._persisted_record_count:
                new_metas = self._meta_records[self._persisted_record_count :]
                for meta in new_metas:
                    validate_transition_metadata(meta, validator=self._validator)

                def _write_merged_transitions(handle: BinaryIO) -> None:
                    with self.transitions_path.open("rb") as existing_handle:
                        shutil.copyfileobj(existing_handle, handle)
                    for meta in new_metas:
                        handle.write(
                            (json.dumps(meta, sort_keys=True) + "\n").encode("utf-8")
                        )

                _atomic_write_via_temp(self.transitions_path, _write_merged_transitions)
        except Exception:
            if index_written:
                if prev_index_bytes is not None:
                    fd, tmp_name = tempfile.mkstemp(
                        prefix=".index.json.",
                        suffix=".rollback",
                        dir=str(self.frames_dir),
                    )
                    tmp_path = Path(tmp_name)
                    try:
                        with os.fdopen(fd, "wb") as handle:
                            handle.write(prev_index_bytes)
                            handle.flush()
                            os.fsync(handle.fileno())
                        os.rename(tmp_path, self.frames_index_path)
                    except OSError:
                        tmp_path.unlink(missing_ok=True)
                else:
                    self.frames_index_path.unlink(missing_ok=True)

            for shard_path in created_shard_paths:
                shard_path.unlink(missing_ok=True)

            if not frames_dir_existed and self.frames_dir.exists():
                try:
                    self.frames_dir.rmdir()
                except OSError:
                    pass
            raise

        self._frame_index = merged_frame_index
        self._pending_frames.clear()
        self._persisted_record_count = len(self._meta_records)
        if self.frames_path.exists():
            self.frames_path.unlink(missing_ok=True)
        self._legacy_frames_mode = False
        self._legacy_frame_keys.clear()
        self._saved_by_instance = True
        return self.transitions_path, self.frames_index_path

    @classmethod
    def load(
        cls,
        root_dir: str | Path,
        *,
        schema_path: Path | None = None,
        shard_size: int = 256,
        max_cached_frames: int = 512,
        max_open_shards: int = 16,
        storage_format: StorageFormat = "packed_zlib",
    ) -> EpisodeReplayStore:
        """Load transition metadata and frame index lazily without decompressing frames into RAM."""
        store = cls(
            root_dir=root_dir,
            schema_path=schema_path,
            shard_size=shard_size,
            max_cached_frames=max_cached_frames,
            max_open_shards=max_open_shards,
            storage_format=storage_format,
        )
        if not store.transitions_path.exists():
            raise FileNotFoundError(
                f"Replay transitions file not found under {store.root_dir}"
            )

        if store.frames_index_path.exists():
            with store.frames_index_path.open("r", encoding="utf-8") as handle:
                raw_index = json.load(handle)
            if not isinstance(raw_index, dict):
                raise ValueError(
                    f"Invalid frame index at {store.frames_index_path}: expected JSON object"
                )
            store._frame_index = {
                str(k): (dict(v) if isinstance(v, dict) else str(v))
                for k, v in raw_index.items()
            }
            available_frame_ids = set(store._frame_index.keys())
        elif store.frames_path.exists():
            store._legacy_frames_mode = True
            with np.load(store.frames_path, allow_pickle=False) as archive:
                store._legacy_frame_keys = set(archive.files)
            available_frame_ids = store._legacy_frame_keys
        else:
            raise FileNotFoundError(
                f"Replay frame index or archive not found under {store.root_dir}"
            )

        with store.transitions_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                meta: dict[str, Any] = json.loads(stripped)
                validate_transition_metadata(meta, validator=store._validator)
                if meta["obs_frame_id"] not in available_frame_ids:
                    raise KeyError(
                        f"Missing obs_frame_id {meta['obs_frame_id']!r} in frame index"
                    )
                if meta["next_obs_frame_id"] not in available_frame_ids:
                    raise KeyError(
                        f"Missing next_obs_frame_id {meta['next_obs_frame_id']!r} in frame index"
                    )
                collision_key = (
                    meta["env_id"],
                    meta["run_id"],
                    meta["episode_id"],
                    meta["step_id"],
                )
                if collision_key in store._seen_keys:
                    raise ValueError(
                        f"Duplicate transition key in {store.transitions_path}: {collision_key}"
                    )
                store._seen_keys.add(collision_key)
                rec_idx = len(store._meta_records)
                store._meta_records.append(meta)
                store._register_record_index(rec_idx, meta)

        store._ensure_episode_links_clean()
        store._persisted_record_count = len(store._meta_records)
        store._loaded_from_disk = True
        store._invalidate_window_cache()
        store.cleanup_staging()
        return store

    def get_episode(
        self,
        episode_id: int,
        env_id: str | None = None,
        run_id: str | None = None,
    ) -> list[TransitionRecord]:
        """Return all transitions belonging to one isolated episode in step order.

        Raises ValueError if ``episode_id`` matches multiple ``(env_id, run_id)`` streams.
        """
        self._ensure_episode_links_clean()
        matching_streams = [
            key
            for key in self._episodes
            if key[2] == episode_id
            and (env_id is None or key[0] == env_id)
            and (run_id is None or key[1] == run_id)
        ]
        if len(matching_streams) > 1:
            streams = [(k[0], k[1]) for k in matching_streams]
            raise ValueError(
                f"Ambiguous episode_id={episode_id} across multiple (env_id, run_id) "
                f"streams: {sorted(streams)}; specify env_id and/or run_id"
            )
        if not matching_streams:
            return []
        return [self.get_transition(i) for i in self._episodes[matching_streams[0]]]

    def train_val_episode_key_split(
        self,
        *,
        val_fraction: float = 0.2,
        seed: int = 0,
        env_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[tuple[EpisodeKey, ...], tuple[EpisodeKey, ...]]:
        """Deterministically split composite ``(env_id, run_id, episode_id)`` keys into disjoint train and validation tuples."""
        _validate_split_params(val_fraction, seed)
        self._ensure_episode_links_clean()
        keys = sorted(
            key
            for key in self._episode_chains
            if (env_id is None or key[0] == env_id)
            and (run_id is None or key[1] == run_id)
        )
        return _split_sorted_sequence(keys, val_fraction=val_fraction, seed=seed)

    def train_val_episode_split(
        self,
        *,
        val_fraction: float = 0.2,
        seed: int = 0,
        env_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Deterministically split single-stream episode IDs into disjoint train and validation tuples.

        Raises ``ValueError`` when multiple ``(env_id, run_id)`` streams match so
        identical ``episode_id`` values from different runs/envs cannot collide across
        splits; pass ``env_id`` and ``run_id`` or use ``train_val_episode_key_split()``.
        """
        _validate_split_params(val_fraction, seed)
        self._ensure_episode_links_clean()
        matching_keys = sorted(
            key
            for key in self._episode_chains
            if (env_id is None or key[0] == env_id)
            and (run_id is None or key[1] == run_id)
        )
        matching_streams = sorted(
            {(ep_env_id, ep_run_id) for (ep_env_id, ep_run_id, _) in matching_keys}
        )
        if len(matching_streams) > 1:
            raise ValueError(
                "train_val_episode_split() cannot safely split across multiple "
                f"(env_id, run_id) streams {matching_streams}; pass env_id and run_id "
                "to narrow to a single stream or use train_val_episode_key_split()"
            )
        ep_ids = sorted({ep_id for (_, _, ep_id) in matching_keys})
        return _split_sorted_sequence(ep_ids, val_fraction=val_fraction, seed=seed)

    def _filtered_episode_chains(
        self,
        *,
        env_id: str | None = None,
        run_id: str | None = None,
        obs_shape: tuple[int, int, int] | None = None,
        episode_ids: Iterable[int] | None = None,
        exclude_episode_ids: Iterable[int] | None = None,
        episode_keys: Iterable[EpisodeKey] | None = None,
        exclude_episode_keys: Iterable[EpisodeKey] | None = None,
    ) -> list[tuple[EpisodeKey, list[list[int]]]]:
        include_set = _normalize_episode_ids(episode_ids, "episode_ids")
        exclude_set = _normalize_episode_ids(exclude_episode_ids, "exclude_episode_ids")
        include_keys = _normalize_episode_keys(episode_keys, "episode_keys")
        exclude_keys = _normalize_episode_keys(exclude_episode_keys, "exclude_episode_keys")
        self._ensure_episode_links_clean()
        grouped: list[tuple[EpisodeKey, list[list[int]]]] = []
        for stream_key in sorted(self._episode_chains.keys()):
            ep_env_id, ep_run_id, ep_id = stream_key
            if env_id is not None and ep_env_id != env_id:
                continue
            if run_id is not None and ep_run_id != run_id:
                continue
            if include_set is not None and ep_id not in include_set:
                continue
            if exclude_set is not None and ep_id in exclude_set:
                continue
            if include_keys is not None and stream_key not in include_keys:
                continue
            if exclude_keys is not None and stream_key in exclude_keys:
                continue
            matching_chains: list[list[int]] = []
            for chain in self._episode_chains[stream_key]:
                if obs_shape is not None:
                    first_shape = tuple(
                        int(d) for d in self._meta_records[chain[0]]["obs_shape"]
                    )
                    if first_shape != obs_shape:
                        continue
                matching_chains.append(chain)
            if matching_chains:
                grouped.append((stream_key, matching_chains))
        return grouped

    def _filtered_chains(
        self,
        *,
        env_id: str | None = None,
        run_id: str | None = None,
        obs_shape: tuple[int, int, int] | None = None,
        episode_ids: Iterable[int] | None = None,
        exclude_episode_ids: Iterable[int] | None = None,
        episode_keys: Iterable[EpisodeKey] | None = None,
        exclude_episode_keys: Iterable[EpisodeKey] | None = None,
    ) -> list[list[int]]:
        return [
            chain
            for _, ep_chains in self._filtered_episode_chains(
                env_id=env_id,
                run_id=run_id,
                obs_shape=obs_shape,
                episode_ids=episode_ids,
                exclude_episode_ids=exclude_episode_ids,
                episode_keys=episode_keys,
                exclude_episode_keys=exclude_episode_keys,
            )
            for chain in ep_chains
        ]

    def _assert_uniform_resolution(
        self,
        indices: list[int] | tuple[int, ...],
        *,
        context: str,
    ) -> None:
        shapes = {
            tuple(int(d) for d in self._meta_records[idx]["obs_shape"])
            for idx in indices
        }
        if len(shapes) > 1:
            raise ValueError(
                f"Mixed observation resolutions {sorted(shapes)} encountered in {context}; "
                "filter explicitly with env_id, run_id, or obs_shape"
            )

    def _compute_valid_window_starts(
        self,
        window_size: int,
        *,
        env_id: str | None = None,
        run_id: str | None = None,
        obs_shape: tuple[int, int, int] | None = None,
        episode_ids: Iterable[int] | None = None,
        exclude_episode_ids: Iterable[int] | None = None,
        episode_keys: Iterable[EpisodeKey] | None = None,
        exclude_episode_keys: Iterable[EpisodeKey] | None = None,
    ) -> tuple[int, ...]:
        w = _validate_positive_int(window_size, "window_size", minimum=1)
        include_set = _normalize_episode_ids(episode_ids, "episode_ids")
        exclude_set = _normalize_episode_ids(exclude_episode_ids, "exclude_episode_ids")
        include_keys = _normalize_episode_keys(episode_keys, "episode_keys")
        exclude_keys = _normalize_episode_keys(exclude_episode_keys, "exclude_episode_keys")
        cache_key: _WindowCacheKey = (
            w,
            env_id,
            run_id,
            obs_shape,
            include_set,
            exclude_set,
            include_keys,
            exclude_keys,
        )
        if cache_key in self._window_cache:
            return self._window_cache[cache_key]

        chains = self._filtered_chains(
            env_id=env_id,
            run_id=run_id,
            obs_shape=obs_shape,
            episode_ids=include_set,
            exclude_episode_ids=exclude_set,
            episode_keys=include_keys,
            exclude_episode_keys=exclude_keys,
        )
        starts: list[int] = []
        for chain in chains:
            if len(chain) >= w:
                starts.extend(chain[: len(chain) - w + 1])

        valid = tuple(starts)
        self._window_cache[cache_key] = valid
        self._window_set_cache[cache_key] = frozenset(valid)
        return valid

    def valid_window_starts(
        self,
        window_size: int,
        *,
        env_id: str | None = None,
        run_id: str | None = None,
        obs_shape: tuple[int, int, int] | None = None,
        episode_ids: Iterable[int] | None = None,
        exclude_episode_ids: Iterable[int] | None = None,
        episode_keys: Iterable[EpisodeKey] | None = None,
        exclude_episode_keys: Iterable[EpisodeKey] | None = None,
    ) -> list[int]:
        """Return start indices for fixed-length windows independent of insertion order."""
        return list(
            self._compute_valid_window_starts(
                window_size,
                env_id=env_id,
                run_id=run_id,
                obs_shape=obs_shape,
                episode_ids=episode_ids,
                exclude_episode_ids=exclude_episode_ids,
                episode_keys=episode_keys,
                exclude_episode_keys=exclude_episode_keys,
            )
        )

    def _follow_chain(self, start: int, max_steps: int) -> list[int]:
        self._ensure_episode_links_clean()
        indices = [start]
        cur = start
        for _ in range(max_steps - 1):
            nxt = self._next_in_episode.get(cur)
            if nxt is None:
                break
            indices.append(nxt)
            cur = nxt
        return indices

    def get_window(self, start: int, window_size: int) -> list[TransitionRecord]:
        """Return a contiguous transition window without crossing episode boundaries."""
        w = _validate_positive_int(window_size, "window_size", minimum=1)
        s = _validate_positive_int(start, "start", minimum=0)
        self._compute_valid_window_starts(w)
        if s not in self._window_set_cache[(w, None, None, None, None, None, None, None)]:
            raise ValueError(
                f"Window starting at {s} of length {w} is invalid or crosses an episode boundary"
            )
        indices = self._follow_chain(s, w)
        return [self.get_transition(i) for i in indices]

    def sample_windows(
        self,
        window_size: int,
        batch_size: int,
        rng: np.random.Generator,
        *,
        env_id: str | None = None,
        run_id: str | None = None,
        obs_shape: tuple[int, int, int] | None = None,
        episode_ids: Iterable[int] | None = None,
        exclude_episode_ids: Iterable[int] | None = None,
        episode_keys: Iterable[EpisodeKey] | None = None,
        exclude_episode_keys: Iterable[EpisodeKey] | None = None,
    ) -> list[list[TransitionRecord]]:
        """Sample fixed-length windows guaranteed to lie within single episodes."""
        w = _validate_positive_int(window_size, "window_size", minimum=1)
        b = _validate_positive_int(batch_size, "batch_size", minimum=1)
        valid_starts = self._compute_valid_window_starts(
            w,
            env_id=env_id,
            run_id=run_id,
            obs_shape=obs_shape,
            episode_ids=episode_ids,
            exclude_episode_ids=exclude_episode_ids,
            episode_keys=episode_keys,
            exclude_episode_keys=exclude_episode_keys,
        )
        if not valid_starts:
            raise ValueError(
                f"No valid windows of length {w} exist without crossing episode boundaries"
            )
        self._assert_uniform_resolution(valid_starts, context="sample_windows")
        chosen = rng.choice(valid_starts, size=b, replace=True)
        return [
            [self.get_transition(i) for i in self._follow_chain(int(s), w)]
            for s in chosen
        ]

    def get_masked_window(self, start: int, window_size: int) -> MaskedWindow:
        """Return a right-padded single-episode window up to ``window_size`` steps."""
        w = _validate_positive_int(window_size, "window_size", minimum=1)
        if isinstance(start, (bool, np.bool_)) or not isinstance(start, (int, np.integer)):
            raise TypeError(f"start must be an integer, got {type(start).__name__}")
        s = int(start)
        n_records = len(self._meta_records)
        if s < 0 or s >= n_records:
            raise ValueError(f"start index {s} out of range [0, {n_records})")

        segment_indices = self._follow_chain(s, w)
        length = len(segment_indices)
        first_meta = self._meta_records[s]
        first_shape = tuple(int(dim) for dim in first_meta["obs_shape"])

        obs_rgb = np.zeros((w, *first_shape), dtype=np.uint8)
        next_obs_rgb = np.zeros((w, *first_shape), dtype=np.uint8)
        action_tokens = np.zeros((w,), dtype=np.int64)
        action_repeats = np.zeros((w,), dtype=np.int64)
        rewards = np.zeros((w,), dtype=np.float32)
        terminated = np.zeros((w,), dtype=bool)
        truncated = np.zeros((w,), dtype=bool)
        valid_mask = np.zeros((w,), dtype=bool)
        step_ids = np.full((w,), -1, dtype=np.int64)
        goals_list: list[str | None] = [None] * w

        for t, rec_idx in enumerate(segment_indices):
            meta = self._meta_records[rec_idx]
            obs_frame = self.get_frame(meta["obs_frame_id"])
            next_obs_frame = self.get_frame(meta["next_obs_frame_id"])
            if obs_frame.shape != first_shape or next_obs_frame.shape != first_shape:
                raise ValueError(
                    f"Inconsistent frame shapes within masked window: expected {first_shape}, "
                    f"got {obs_frame.shape} and {next_obs_frame.shape}"
                )
            obs_rgb[t] = obs_frame
            next_obs_rgb[t] = next_obs_frame
            action_tokens[t] = int(meta["action_token"])
            action_repeats[t] = int(meta["action_repeat"])
            rewards[t] = float(meta["reward"])
            terminated[t] = bool(meta["terminated"])
            truncated[t] = bool(meta["truncated"])
            valid_mask[t] = True
            step_ids[t] = int(meta["step_id"])
            goals_list[t] = meta["goal"]

        return MaskedWindow(
            obs_rgb=_freeze_array(obs_rgb),
            next_obs_rgb=_freeze_array(next_obs_rgb),
            action_tokens=_freeze_array(action_tokens),
            action_repeats=_freeze_array(action_repeats),
            rewards=_freeze_array(rewards),
            terminated=_freeze_array(terminated),
            truncated=_freeze_array(truncated),
            valid_mask=_freeze_array(valid_mask),
            length=length,
            env_id=str(first_meta["env_id"]),
            run_id=str(first_meta["run_id"]),
            episode_id=int(first_meta["episode_id"]),
            step_ids=_freeze_array(step_ids),
            goal=goals_list[0],
            goals=tuple(goals_list),
        )

    def sample_masked_windows(
        self,
        window_size: int,
        batch_size: int,
        rng: np.random.Generator,
        *,
        env_id: str | None = None,
        run_id: str | None = None,
        obs_shape: tuple[int, int, int] | None = None,
        episode_ids: Iterable[int] | None = None,
        exclude_episode_ids: Iterable[int] | None = None,
        episode_keys: Iterable[EpisodeKey] | None = None,
        exclude_episode_keys: Iterable[EpisodeKey] | None = None,
        sampling_mode: SamplingMode = "full_or_episode_start",
    ) -> MaskedWindowBatch:
        """Sample a batch of right-padded single-episode windows with explicit ``valid_mask``.

        Sampling modes (all invariant to episode insertion order and never crossing
        episode boundaries, terminal/truncated transitions, or missing-``step_id`` gaps):
        - ``"full_or_episode_start"`` (default): avoids tail-fragment oversampling by using
          all full-length starts ``[0 .. L-W]`` for contiguous chains with ``L >= W``, and
          ``[0]`` for short chains with ``L < W``. For ``L >= W``, terminal/truncated steps
          appear at ``t = W - 1`` (not ``t = 0``), so training losses should aggregate over
          all ``valid_mask`` positions.
        - ``"episode_uniform"``: groups contiguous chains by logical episode
          ``(env_id, run_id, episode_id)`` first and samples an episode uniformly (so
          gapped episodes do not gain extra weight), then picks a start uniformly from that
          episode's ``[0 .. max(0, L-W)]`` chain starts.
        - ``"episode_uniform_all_starts"``: samples a logical episode uniformly first, then
          samples any transition start ``0 .. L-1`` within that episode uniformly so
          terminal/truncated steps also appear at ``t = 0`` (with ``valid_mask`` masking
          right-padded positions).
        - ``"uniform_transition"``: samples uniformly across all filtered transition indices
          (including trailing sub-window tails of lengths ``1 .. W-1`` and terminal steps).
        """
        w = _validate_positive_int(window_size, "window_size", minimum=1)
        b = _validate_positive_int(batch_size, "batch_size", minimum=1)
        if sampling_mode not in (
            "full_or_episode_start",
            "episode_uniform",
            "episode_uniform_all_starts",
            "uniform_transition",
        ):
            raise ValueError(f"Unsupported sampling_mode: {sampling_mode!r}")

        grouped = self._filtered_episode_chains(
            env_id=env_id,
            run_id=run_id,
            obs_shape=obs_shape,
            episode_ids=episode_ids,
            exclude_episode_ids=exclude_episode_ids,
            episode_keys=episode_keys,
            exclude_episode_keys=exclude_episode_keys,
        )
        if not grouped:
            raise ValueError("No transitions available for sample_masked_windows")

        chains = [chain for _, ep_chains in grouped for chain in ep_chains]
        all_indices = [idx for chain in chains for idx in chain]
        self._assert_uniform_resolution(all_indices, context="sample_masked_windows")

        if sampling_mode == "uniform_transition":
            chosen_indices = [int(x) for x in rng.choice(all_indices, size=b, replace=True)]
        elif sampling_mode == "full_or_episode_start":
            starts: list[int] = []
            for chain in chains:
                if len(chain) >= w:
                    starts.extend(chain[: len(chain) - w + 1])
                else:
                    starts.append(chain[0])
            chosen_indices = [int(x) for x in rng.choice(starts, size=b, replace=True)]
        elif sampling_mode == "episode_uniform":
            ep_starts_list: list[list[int]] = []
            for _, ep_chains in grouped:
                ep_starts: list[int] = []
                for chain in ep_chains:
                    if len(chain) >= w:
                        ep_starts.extend(chain[: len(chain) - w + 1])
                    else:
                        ep_starts.append(chain[0])
                ep_starts_list.append(ep_starts)
            chosen_eps = rng.integers(0, len(ep_starts_list), size=b)
            chosen_indices = [
                int(ep_starts_list[int(e_idx)][int(rng.integers(0, len(ep_starts_list[int(e_idx)])))])
                for e_idx in chosen_eps
            ]
        else:  # episode_uniform_all_starts
            ep_all_starts = [
                [idx for chain in ep_chains for idx in chain]
                for _, ep_chains in grouped
            ]
            chosen_eps = rng.integers(0, len(ep_all_starts), size=b)
            chosen_indices = [
                int(ep_all_starts[int(e_idx)][int(rng.integers(0, len(ep_all_starts[int(e_idx)])))])
                for e_idx in chosen_eps
            ]

        windows = [self.get_masked_window(idx, w) for idx in chosen_indices]

        return MaskedWindowBatch(
            obs_rgb=_freeze_array(np.stack([win.obs_rgb for win in windows], axis=0)),
            next_obs_rgb=_freeze_array(
                np.stack([win.next_obs_rgb for win in windows], axis=0)
            ),
            action_tokens=_freeze_array(
                np.stack([win.action_tokens for win in windows], axis=0)
            ),
            action_repeats=_freeze_array(
                np.stack([win.action_repeats for win in windows], axis=0)
            ),
            rewards=_freeze_array(np.stack([win.rewards for win in windows], axis=0)),
            terminated=_freeze_array(
                np.stack([win.terminated for win in windows], axis=0)
            ),
            truncated=_freeze_array(
                np.stack([win.truncated for win in windows], axis=0)
            ),
            valid_mask=_freeze_array(
                np.stack([win.valid_mask for win in windows], axis=0)
            ),
            lengths=_freeze_array(
                np.asarray([win.length for win in windows], dtype=np.int64)
            ),
            env_ids=tuple(win.env_id for win in windows),
            run_ids=tuple(win.run_id for win in windows),
            episode_ids=_freeze_array(
                np.asarray([win.episode_id for win in windows], dtype=np.int64)
            ),
            step_ids=_freeze_array(
                np.stack([win.step_ids for win in windows], axis=0)
            ),
            goals=tuple(win.goal for win in windows),
            step_goals=tuple(win.goals for win in windows),
        )
