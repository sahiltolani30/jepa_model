"""Compressed binary frame storage and schema-validated transition persistence."""

from __future__ import annotations

import hashlib
import json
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


def compute_frame_id(rgb: np.ndarray) -> str:
    """Compute a content-addressed identifier for a uint8 [H, W, 3] RGB frame."""
    hasher = hashlib.sha256()
    hasher.update(f"{rgb.shape}:{rgb.dtype}:".encode("ascii"))
    hasher.update(np.ascontiguousarray(rgb).tobytes())
    return f"sha256_{hasher.hexdigest()[:24]}"


class EpisodeReplayStore:
    """Replay storage pairing compressed RGB frames (.npz) with JSONL metadata."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        schema_path: Path | None = None,
    ) -> None:
        self._root_dir = Path(root_dir)
        self._schema = load_transition_schema(schema_path)
        self._frames: dict[str, np.ndarray] = {}
        self._records: list[TransitionRecord] = []

    @property
    def root_dir(self) -> Path:
        return self._root_dir

    @property
    def transitions_path(self) -> Path:
        return self._root_dir / "transitions.jsonl"

    @property
    def frames_path(self) -> Path:
        return self._root_dir / "frames.npz"

    def __len__(self) -> int:
        return len(self._records)

    @property
    def records(self) -> tuple[TransitionRecord, ...]:
        return tuple(self._records)

    def add_transition(
        self,
        *,
        env_id: str,
        episode_id: int,
        step_id: int,
        seed: int | None,
        obs_rgb: np.ndarray,
        next_obs_rgb: np.ndarray,
        action_native: int,
        action_token: int,
        action_repeat: int,
        reward: float,
        terminated: bool,
        truncated: bool,
        goal: str | None = None,
    ) -> TransitionRecord:
        """Validate, deduplicate RGB frames, and append a transition record."""
        obs_frame_id = compute_frame_id(obs_rgb)
        next_obs_frame_id = compute_frame_id(next_obs_rgb)

        record = TransitionRecord(
            schema_version=SCHEMA_VERSION,
            preprocessing_version=PREPROCESSING_VERSION,
            env_id=env_id,
            episode_id=episode_id,
            step_id=step_id,
            seed=seed,
            obs_rgb=obs_rgb,
            next_obs_rgb=next_obs_rgb,
            obs_frame_id=obs_frame_id,
            next_obs_frame_id=next_obs_frame_id,
            action_native=action_native,
            action_token=action_token,
            action_repeat=action_repeat,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            goal=goal,
        )
        validate_transition_metadata(record.metadata_dict(), schema=self._schema)

        if obs_frame_id not in self._frames:
            self._frames[obs_frame_id] = record.obs_rgb
        if next_obs_frame_id not in self._frames:
            self._frames[next_obs_frame_id] = record.next_obs_rgb
        self._records.append(record)
        return record

    def save(self) -> tuple[Path, Path]:
        """Persist compressed frames and validated transition metadata to disk."""
        self._root_dir.mkdir(parents=True, exist_ok=True)
        with self.transitions_path.open("w", encoding="utf-8") as handle:
            for record in self._records:
                meta = record.metadata_dict()
                validate_transition_metadata(meta, schema=self._schema)
                handle.write(json.dumps(meta, sort_keys=True) + "\n")

        np.savez_compressed(self.frames_path, **self._frames)
        return self.transitions_path, self.frames_path

    @classmethod
    def load(
        cls,
        root_dir: str | Path,
        *,
        schema_path: Path | None = None,
    ) -> EpisodeReplayStore:
        """Load persisted transitions and compressed RGB frames from disk."""
        store = cls(root_dir=root_dir, schema_path=schema_path)
        if not store.transitions_path.exists() or not store.frames_path.exists():
            raise FileNotFoundError(
                f"Replay files not found under {store.root_dir}"
            )

        with np.load(store.frames_path, allow_pickle=False) as archive:
            for key in archive.files:
                arr = np.ascontiguousarray(archive[key])
                arr.setflags(write=False)
                store._frames[key] = arr

        with store.transitions_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                meta: dict[str, Any] = json.loads(stripped)
                validate_transition_metadata(meta, schema=store._schema)
                obs_rgb = store._frames[meta["obs_frame_id"]]
                next_obs_rgb = store._frames[meta["next_obs_frame_id"]]
                record = TransitionRecord(
                    schema_version=meta["schema_version"],
                    preprocessing_version=meta["preprocessing_version"],
                    env_id=meta["env_id"],
                    episode_id=meta["episode_id"],
                    step_id=meta["step_id"],
                    seed=meta["seed"],
                    obs_rgb=obs_rgb,
                    next_obs_rgb=next_obs_rgb,
                    obs_frame_id=meta["obs_frame_id"],
                    next_obs_frame_id=meta["next_obs_frame_id"],
                    action_native=meta["action_native"],
                    action_token=meta["action_token"],
                    action_repeat=meta["action_repeat"],
                    reward=meta["reward"],
                    terminated=meta["terminated"],
                    truncated=meta["truncated"],
                    goal=meta["goal"],
                )
                store._records.append(record)
        return store

    def get_episode(self, episode_id: int) -> list[TransitionRecord]:
        """Return all transitions belonging to a single episode in step order."""
        ep_records = [r for r in self._records if r.episode_id == episode_id]
        ep_records.sort(key=lambda r: r.step_id)
        return ep_records

    def valid_window_starts(self, window_size: int) -> list[int]:
        """Return start indices for fixed-length transition windows that never cross episode boundaries."""
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        n_records = len(self._records)
        if n_records < window_size:
            return []

        valid_starts: list[int] = []
        for start in range(n_records - window_size + 1):
            is_valid = True
            for offset in range(window_size - 1):
                cur = self._records[start + offset]
                nxt = self._records[start + offset + 1]
                if cur.episode_id != nxt.episode_id:
                    is_valid = False
                    break
                if nxt.step_id != cur.step_id + 1:
                    is_valid = False
                    break
                if cur.terminated or cur.truncated:
                    is_valid = False
                    break
                if not np.array_equal(cur.next_obs_rgb, nxt.obs_rgb):
                    is_valid = False
                    break
            if is_valid:
                valid_starts.append(start)
        return valid_starts

    def get_window(self, start: int, window_size: int) -> list[TransitionRecord]:
        """Return a contiguous transition window after verifying it does not cross episode boundaries."""
        valid = set(self.valid_window_starts(window_size))
        if start not in valid:
            raise ValueError(
                f"Window [{start}, {start + window_size}) is invalid or crosses an episode boundary"
            )
        return list(self._records[start : start + window_size])

    def sample_windows(
        self,
        window_size: int,
        batch_size: int,
        rng: np.random.Generator,
    ) -> list[list[TransitionRecord]]:
        """Sample fixed-length windows guaranteed to lie within single episodes."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        valid_starts = self.valid_window_starts(window_size)
        if not valid_starts:
            raise ValueError(
                f"No valid windows of length {window_size} exist without crossing episode boundaries"
            )
        chosen = rng.choice(valid_starts, size=batch_size, replace=True)
        return [list(self._records[int(s) : int(s) + window_size]) for s in chosen]
