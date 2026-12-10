"""Sharded compressed binary frame storage and schema-validated transition persistence."""

from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from acwl.contracts.types import TransitionRecord
from acwl.contracts.validation import (
    PREPROCESSING_VERSION,
    SCHEMA_VERSION,
    load_transition_schema,
    validate_transition_metadata,
)

_RECORD_HAS_RUN_ID = any(f.name == "run_id" for f in fields(TransitionRecord))
_SHARD_NAME_RE = re.compile(r"^shard_(\d+)\.npz$")


def compute_frame_id(rgb: np.ndarray) -> str:
    """Compute a content-addressed identifier for a uint8 [H, W, 3] RGB frame."""
    hasher = hashlib.sha256()
    hasher.update(f"{rgb.shape}:{rgb.dtype}:".encode("ascii"))
    hasher.update(np.ascontiguousarray(rgb).tobytes())
    return f"sha256_{hasher.hexdigest()[:24]}"


def _validate_positive_int(value: int, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    ival = int(value)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}")
    return ival


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string")
    return run_id


@dataclass(frozen=True)
class MaskedWindow:
    """Right-padded single-episode transition window with explicit valid mask."""

    obs_rgb: np.ndarray
    next_obs_rgb: np.ndarray
    action_tokens: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    valid_mask: np.ndarray
    length: int


@dataclass(frozen=True)
class MaskedWindowBatch:
    """Batch of right-padded single-episode transition windows with explicit valid masks."""

    obs_rgb: np.ndarray
    next_obs_rgb: np.ndarray
    action_tokens: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    valid_mask: np.ndarray
    lengths: np.ndarray


class EpisodeReplayStore:
    """Replay storage pairing sharded compressed RGB frames (.npz) with JSONL metadata."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        schema_path: Path | None = None,
        shard_size: int = 256,
        max_cached_frames: int = 512,
    ) -> None:
        self._root_dir = Path(root_dir)
        self._schema = load_transition_schema(schema_path)
        self._shard_size = _validate_positive_int(shard_size, "shard_size", minimum=1)
        self._max_cached_frames = _validate_positive_int(
            max_cached_frames, "max_cached_frames", minimum=0
        )

        # Lightweight transition metadata kept separate from pixel arrays.
        self._meta_records: list[dict[str, Any]] = []
        self._seen_keys: set[tuple[str, str, int, int]] = set()
        self._persisted_record_count: int = 0

        # Sharded frame index & bounded LRU cache.
        self._frame_index: dict[str, str] = {}
        self._pending_frames: dict[str, np.ndarray] = {}
        self._frame_cache: OrderedDict[str, np.ndarray] = OrderedDict()

        # Legacy single-file frames.npz read fallback state.
        self._legacy_frames_mode: bool = False
        self._legacy_frame_keys: set[str] = set()

        # Per-window-size cached valid start indices, invalidated when records change.
        self._window_cache: dict[int, tuple[int, ...]] = {}
        self._window_set_cache: dict[int, frozenset[int]] = {}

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
    def shard_size(self) -> int:
        return self._shard_size

    @property
    def max_cached_frames(self) -> int:
        return self._max_cached_frames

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
        """Materialize all transition records (loads frames on demand)."""
        return tuple(self.get_transition(i) for i in range(len(self._meta_records)))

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

    def get_frame(self, frame_id: str) -> np.ndarray:
        """Return a read-only uint8 RGB frame by frame_id using the bounded LRU cache."""
        if frame_id in self._frame_cache:
            self._frame_cache.move_to_end(frame_id)
            return self._frame_cache[frame_id]

        if frame_id in self._pending_frames:
            arr = self._pending_frames[frame_id]
            self._cache_put(frame_id, arr)
            return arr

        shard_name = self._frame_index.get(frame_id)
        if shard_name is not None:
            shard_path = self.frames_dir / shard_name
            with np.load(shard_path, allow_pickle=False) as archive:
                if frame_id not in archive.files:
                    raise KeyError(
                        f"Frame {frame_id!r} missing from shard {shard_path}"
                    )
                arr = np.ascontiguousarray(archive[frame_id])
            arr.setflags(write=False)
            self._cache_put(frame_id, arr)
            return arr

        if self._legacy_frames_mode and self.frames_path.exists():
            with np.load(self.frames_path, allow_pickle=False) as archive:
                if frame_id not in archive.files:
                    raise KeyError(
                        f"Frame {frame_id!r} missing from legacy archive {self.frames_path}"
                    )
                arr = np.ascontiguousarray(archive[frame_id])
            arr.setflags(write=False)
            self._cache_put(frame_id, arr)
            return arr

        raise KeyError(f"Unknown frame_id: {frame_id}")

    def _build_record_from_meta(self, meta: dict[str, Any]) -> TransitionRecord:
        obs_rgb = self.get_frame(meta["obs_frame_id"])
        next_obs_rgb = self.get_frame(meta["next_obs_frame_id"])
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
        validate_transition_metadata(meta, schema=self._schema)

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

        self._meta_records.append(meta)
        self._invalidate_window_cache()
        return record

    def _next_shard_index(self) -> int:
        max_idx = -1
        for shard_name in self._frame_index.values():
            match = _SHARD_NAME_RE.match(shard_name)
            if match:
                max_idx = max(max_idx, int(match.group(1)))
        if self.frames_dir.exists():
            for path in self.frames_dir.iterdir():
                match = _SHARD_NAME_RE.match(path.name)
                if match:
                    max_idx = max(max_idx, int(match.group(1)))
        return max_idx + 1

    def save(self) -> tuple[Path, Path]:
        """Incrementally flush new shards and transition metadata without rewriting persisted shards."""
        self._root_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)

        # If loaded from legacy frames.npz, migrate legacy frames once into shards so index.json is complete.
        if self._legacy_frames_mode and self.frames_path.exists():
            with np.load(self.frames_path, allow_pickle=False) as archive:
                for key in archive.files:
                    if key not in self._frame_index and key not in self._pending_frames:
                        arr = np.ascontiguousarray(archive[key])
                        arr.setflags(write=False)
                        self._pending_frames[key] = arr
            self._legacy_frames_mode = False
            self._legacy_frame_keys.clear()

        shards_written = False
        if self._pending_frames:
            pending_items = list(self._pending_frames.items())
            next_idx = self._next_shard_index()
            for offset in range(0, len(pending_items), self._shard_size):
                chunk = pending_items[offset : offset + self._shard_size]
                shard_name = f"shard_{next_idx:05d}.npz"
                shard_path = self.frames_dir / shard_name
                np.savez_compressed(shard_path, **{fid: arr for fid, arr in chunk})
                for fid, _ in chunk:
                    self._frame_index[fid] = shard_name
                next_idx += 1
            self._pending_frames.clear()
            shards_written = True

        if shards_written or not self.frames_index_path.exists():
            with self.frames_index_path.open("w", encoding="utf-8") as handle:
                json.dump(self._frame_index, handle, indent=2, sort_keys=True)

        if self._persisted_record_count == 0 or not self.transitions_path.exists():
            with self.transitions_path.open("w", encoding="utf-8") as handle:
                for meta in self._meta_records:
                    validate_transition_metadata(meta, schema=self._schema)
                    handle.write(json.dumps(meta, sort_keys=True) + "\n")
            self._persisted_record_count = len(self._meta_records)
        elif len(self._meta_records) > self._persisted_record_count:
            with self.transitions_path.open("a", encoding="utf-8") as handle:
                for meta in self._meta_records[self._persisted_record_count :]:
                    validate_transition_metadata(meta, schema=self._schema)
                    handle.write(json.dumps(meta, sort_keys=True) + "\n")
            self._persisted_record_count = len(self._meta_records)

        return self.transitions_path, self.frames_index_path

    @classmethod
    def load(
        cls,
        root_dir: str | Path,
        *,
        schema_path: Path | None = None,
        shard_size: int = 256,
        max_cached_frames: int = 512,
    ) -> EpisodeReplayStore:
        """Load transition metadata and frame index lazily without decompressing frames into RAM."""
        store = cls(
            root_dir=root_dir,
            schema_path=schema_path,
            shard_size=shard_size,
            max_cached_frames=max_cached_frames,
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
            store._frame_index = {str(k): str(v) for k, v in raw_index.items()}
            available_frame_ids = set(store._frame_index.keys())
        elif store.frames_path.exists():
            store._legacy_frames_mode = True
            with np.load(store.frames_path, allow_pickle=False) as archive:
                # archive.files inspects zip directory metadata only; no array decompression.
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
                validate_transition_metadata(meta, schema=store._schema)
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
                store._meta_records.append(meta)

        store._persisted_record_count = len(store._meta_records)
        store._invalidate_window_cache()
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
        matching_indices: list[int] = []
        distinct_streams: set[tuple[str, str]] = set()
        for idx, meta in enumerate(self._meta_records):
            if meta["episode_id"] != episode_id:
                continue
            if env_id is not None and meta["env_id"] != env_id:
                continue
            if run_id is not None and meta["run_id"] != run_id:
                continue
            matching_indices.append(idx)
            distinct_streams.add((meta["env_id"], meta["run_id"]))

        if len(distinct_streams) > 1:
            raise ValueError(
                f"Ambiguous episode_id={episode_id} across multiple (env_id, run_id) "
                f"streams: {sorted(distinct_streams)}; specify env_id and/or run_id"
            )

        matching_indices.sort(key=lambda i: self._meta_records[i]["step_id"])
        return [self.get_transition(i) for i in matching_indices]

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

    def _compute_valid_window_starts(self, window_size: int) -> tuple[int, ...]:
        w = _validate_positive_int(window_size, "window_size", minimum=1)
        if w in self._window_cache:
            return self._window_cache[w]

        n_records = len(self._meta_records)
        if n_records < w:
            valid = ()
        else:
            starts: list[int] = []
            for start in range(n_records - w + 1):
                is_valid = True
                for offset in range(w - 1):
                    cur = self._meta_records[start + offset]
                    nxt = self._meta_records[start + offset + 1]
                    if not self._is_contiguous_pair(cur, nxt):
                        is_valid = False
                        break
                if is_valid:
                    starts.append(start)
            valid = tuple(starts)

        self._window_cache[w] = valid
        self._window_set_cache[w] = frozenset(valid)
        return valid

    def valid_window_starts(self, window_size: int) -> list[int]:
        """Return start indices for fixed-length transition windows that never cross episode boundaries."""
        return list(self._compute_valid_window_starts(window_size))

    def get_window(self, start: int, window_size: int) -> list[TransitionRecord]:
        """Return a contiguous transition window after verifying it does not cross episode boundaries."""
        w = _validate_positive_int(window_size, "window_size", minimum=1)
        self._compute_valid_window_starts(w)
        if start not in self._window_set_cache[w]:
            raise ValueError(
                f"Window [{start}, {start + w}) is invalid or crosses an episode boundary"
            )
        return [self.get_transition(i) for i in range(start, start + w)]

    def sample_windows(
        self,
        window_size: int,
        batch_size: int,
        rng: np.random.Generator,
    ) -> list[list[TransitionRecord]]:
        """Sample fixed-length windows guaranteed to lie within single episodes."""
        w = _validate_positive_int(window_size, "window_size", minimum=1)
        b = _validate_positive_int(batch_size, "batch_size", minimum=1)
        valid_starts = self._compute_valid_window_starts(w)
        if not valid_starts:
            raise ValueError(
                f"No valid windows of length {w} exist without crossing episode boundaries"
            )
        chosen = rng.choice(valid_starts, size=b, replace=True)
        return [
            [self.get_transition(i) for i in range(int(s), int(s) + w)]
            for s in chosen
        ]

    def get_masked_window(self, start: int, window_size: int) -> MaskedWindow:
        """Return a right-padded single-episode window up to ``window_size`` steps.

        Collects contiguous transitions within the same ``(env_id, run_id, episode_id)``
        starting at ``start``, stopping at episode termination, truncation, or boundary.
        Remaining positions up to ``window_size`` are zero-padded with ``valid_mask=False``.
        """
        w = _validate_positive_int(window_size, "window_size", minimum=1)
        if isinstance(start, bool) or not isinstance(start, (int, np.integer)):
            raise TypeError(f"start must be an integer, got {type(start).__name__}")
        s = int(start)
        n_records = len(self._meta_records)
        if s < 0 or s >= n_records:
            raise ValueError(f"start index {s} out of range [0, {n_records})")

        segment_indices = [s]
        for offset in range(1, w):
            idx = s + offset
            if idx >= n_records:
                break
            cur = self._meta_records[idx - 1]
            nxt = self._meta_records[idx]
            if not self._is_contiguous_pair(cur, nxt):
                break
            segment_indices.append(idx)

        length = len(segment_indices)
        first_shape = tuple(int(dim) for dim in self._meta_records[s]["obs_shape"])
        obs_rgb = np.zeros((w, *first_shape), dtype=np.uint8)
        next_obs_rgb = np.zeros((w, *first_shape), dtype=np.uint8)
        action_tokens = np.zeros((w,), dtype=np.int64)
        rewards = np.zeros((w,), dtype=np.float32)
        terminated = np.zeros((w,), dtype=bool)
        truncated = np.zeros((w,), dtype=bool)
        valid_mask = np.zeros((w,), dtype=bool)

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
            rewards[t] = float(meta["reward"])
            terminated[t] = bool(meta["terminated"])
            truncated[t] = bool(meta["truncated"])
            valid_mask[t] = True

        return MaskedWindow(
            obs_rgb=obs_rgb,
            next_obs_rgb=next_obs_rgb,
            action_tokens=action_tokens,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            valid_mask=valid_mask,
            length=length,
        )

    def sample_masked_windows(
        self,
        window_size: int,
        batch_size: int,
        rng: np.random.Generator,
        *,
        env_id: str | None = None,
        run_id: str | None = None,
    ) -> MaskedWindowBatch:
        """Sample a batch of right-padded single-episode windows with explicit ``valid_mask``.

        Handles episodes shorter than ``window_size`` and trailing episode segments without
        ever crossing episode, run, or environment boundaries.
        """
        w = _validate_positive_int(window_size, "window_size", minimum=1)
        b = _validate_positive_int(batch_size, "batch_size", minimum=1)

        candidate_indices = [
            idx
            for idx, meta in enumerate(self._meta_records)
            if (env_id is None or meta["env_id"] == env_id)
            and (run_id is None or meta["run_id"] == run_id)
        ]
        if not candidate_indices:
            raise ValueError("No transitions available for sample_masked_windows")

        chosen = rng.choice(candidate_indices, size=b, replace=True)
        windows = [self.get_masked_window(int(idx), w) for idx in chosen]

        first_shape = windows[0].obs_rgb.shape[1:]
        for win in windows[1:]:
            if win.obs_rgb.shape[1:] != first_shape:
                raise ValueError(
                    "Cannot stack masked windows with differing observation shapes: "
                    f"{first_shape} vs {win.obs_rgb.shape[1:]}"
                )

        return MaskedWindowBatch(
            obs_rgb=np.stack([win.obs_rgb for win in windows], axis=0),
            next_obs_rgb=np.stack([win.next_obs_rgb for win in windows], axis=0),
            action_tokens=np.stack([win.action_tokens for win in windows], axis=0),
            rewards=np.stack([win.rewards for win in windows], axis=0),
            terminated=np.stack([win.terminated for win in windows], axis=0),
            truncated=np.stack([win.truncated for win in windows], axis=0),
            valid_mask=np.stack([win.valid_mask for win in windows], axis=0),
            lengths=np.asarray([win.length for win in windows], dtype=np.int64),
        )
