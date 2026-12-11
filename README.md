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

`EpisodeReplayStore` persists schema-validated transition metadata in `transitions.jsonl` (keyed and isolated by `(env_id, run_id, episode_id, step_id)`) and deduplicated content-addressed RGB frames (`sha256_...`) in sharded binary files under `frames/` (`shard_00000.bin`, ... indexed by `frames/index.json`):
- `storage_format="packed_zlib"` (default): offset-indexed zlib-compressed binary frame records enabling O(1) single-frame reads via bounded open file handles without parsing a ZIP archive per cache miss.
- `storage_format="mmap"`: offset-indexed uncompressed binary shards read via bounded `mmap` mappings for zero-decompression training throughput.
- Read-only fallback is retained for legacy `shard_XXXXX.npz` and single-file `frames.npz` archives. Calling `save()` on an existing directory without `load()` raises `FileExistsError` by default (`mode="error"`), while `mode="append"` safely merges new non-colliding records and `mode="overwrite"` creates a timestamped backup under `backups/` (`backup=True`) before replacing data. All writes use temp files + `fsync` + `os.replace`.

Window indexing links transitions by `(env_id, run_id, episode_id)` sorted by `step_id` and verified with `next_obs_frame_id == obs_frame_id`, making window construction independent of insertion order (including interleaved multi-environment/multi-episode streams).

For episodes shorter than `window_size` or trailing segments near episode boundaries, `get_masked_window(start, window_size)` and `sample_masked_windows(window_size, batch_size, rng, ...)` return `MaskedWindow` / `MaskedWindowBatch` (retaining `action_repeats`, `goal`/`goals`, `env_id`, `run_id`, `episode_id`, and `step_ids`) without crossing episode boundaries or mixing distinct observation resolutions:
- Valid contiguous steps starting at `start` (length `1 <= L <= window_size`) occupy indices `0 .. L-1` with `valid_mask[..., :L] = True`.
- Remaining tail positions `L .. window_size - 1` are **right-padded** with:
  - `obs_rgb`, `next_obs_rgb`: `0` (`uint8`, shape `(..., window_size, H, W, 3)`)
  - `action_tokens`, `action_repeats`: `0` (`int64`, shape `(..., window_size)`)
  - `step_ids`: `-1` (`int64`, shape `(..., window_size)`)
  - `rewards`: `0.0` (`float32`, shape `(..., window_size)`)
  - `terminated`, `truncated`, `valid_mask`: `False` (`bool`, shape `(..., window_size)`)
  - `goals` / `step_goals`: `None`
- `sampling_mode`: `"full_or_episode_start"` (default, samples full-length windows `[0 .. L-W]` for `L >= W` and `[0]` for `L < W` to avoid oversampling short trailing fragments), `"episode_uniform"` (samples episodes uniformly before choosing a window start), or `"uniform_transition"` (samples uniformly across all transitions, including short tail fragments).

## Setup

```bash
uv sync
```

## Run Tests

```bash
uv run pytest
```
