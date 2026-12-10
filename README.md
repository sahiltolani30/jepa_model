# Action-Conditioned World Learner (ACWL)

Research prototype for action-conditioned visual world modeling and planning.

## Current Milestone Status

- **M0 — Repository and environment contracts**: Implemented (`AgentObservation`, `PrivilegedDiagnostics`, `EnvStep`, `ActionSpaceSpec`, normalized Gymnasium adapter, `DeterministicToyEnv`, seeding/config/logging utilities, random-action rollout collector, sharded compressed transition storage with `(env_id, run_id, episode_id)` isolation and masked window sampling).
- **M1 — MiniGrid pixel-only adapter**: Implemented (`MiniGridPixelAdapter` using `render_mode="rgb_array"`, runtime `action_space` mapping, optional external `goal` flag, pre-reset frame capture across same-step autoresets, and privileged-state isolation).

> Note: JEPA encoders/predictors, reward/value heads, MPC planners, object slots, LLMs, and drone control are intentionally **not** implemented in M0/M1.

## Documentation Index

Authoritative source documents present in this repository:
- `README.md` — setup, test commands, replay storage & masked-window contracts
- `docs/00_PROJECT_BRIEF.md` — research questions, falsifiable hypotheses, MVP scope, and success criteria
- `docs/02_MATHEMATICAL_SPEC.md` — notation, representation, transition, and loss equations
- `docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` — Gymnasium boundary, observation/diagnostics separation, and transition metadata contract
- `docs/06_IMPLEMENTATION_PLAN.md` — milestone plan (`M0`–`M8`) and acceptance gates
- `docs/07_CODING_AGENT_RULES.md` — engineering and scientific-integrity rules for coding agents

Missing / unprovided source documents (not present in this repository; do not invent specs for them):
- `docs/01_ARCHITECTURE.md` — missing/unprovided
- `docs/04_*` — missing/unprovided
- `docs/05_TRAINING_AND_EVALUATION.md` — missing/unprovided

## Replay Storage & Masked Window Padding/Masking

`EpisodeReplayStore` persists validated transition metadata in `transitions.jsonl` (keyed and isolated by `(env_id, run_id, episode_id, step_id)`) and deduplicated content-addressed RGB frames (`sha256_...`) in sharded compressed archives `frames/shard_00000.npz`, `frames/shard_00001.npz`, ... indexed by `frames/index.json` (with read fallback for legacy single-file `frames.npz`). Frames are loaded lazily via a bounded LRU cache (`max_cached_frames`).

For episodes shorter than `window_size` or trailing segments near episode boundaries, `get_masked_window(start, window_size)` and `sample_masked_windows(window_size, batch_size, rng)` return `MaskedWindow` / `MaskedWindowBatch` without ever crossing `(env_id, run_id, episode_id)` boundaries or `terminated`/`truncated` transitions:
- Valid contiguous steps starting at `start` (length `1 <= L <= window_size`) occupy indices `0 .. L-1` with `valid_mask[..., :L] = True`.
- Remaining tail positions `L .. window_size - 1` are **right-padded** with:
  - `obs_rgb`, `next_obs_rgb`: `0` (`uint8`, shape `(..., window_size, H, W, 3)`)
  - `action_tokens`: `0` (`int64`, shape `(..., window_size)`)
  - `rewards`: `0.0` (`float32`, shape `(..., window_size)`)
  - `terminated`, `truncated`: `False` (`bool`, shape `(..., window_size)`)
  - `valid_mask`: `False` (`bool`, shape `(..., window_size)`)
- `MaskedWindow.length` / `MaskedWindowBatch.lengths` (`int64`) record `L` (`== valid_mask.sum(axis=-1)`), so downstream loss and rollout code must mask out positions where `valid_mask` is `False`.

## Setup

```bash
uv sync
```

## Run Tests

```bash
uv run pytest
```
