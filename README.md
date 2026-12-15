# Action-Conditioned World Learner (ACWL)

Research prototype for action-conditioned visual world modeling and planning.

## Current Milestone Status

- **M0 — Repository and environment contracts**: Implemented (`AgentObservation`, `PrivilegedDiagnostics`, `EnvStep`, `ActionSpaceSpec`, normalized Gymnasium adapter, `DeterministicToyEnv`, seeding/config/logging utilities, random-action rollout collector, sharded compressed transition storage with `(env_id, run_id, episode_id)` isolation and masked window sampling).
- **M1 — MiniGrid pixel-only adapter**: Implemented (`MiniGridPixelAdapter` using `render_mode="rgb_array"`, runtime `action_space` mapping, optional external `goal` flag, pre-reset frame capture across same-step autoresets, and privileged-state isolation).
- **M2 — Action-conditioned latent world model**: Implemented (`PixelEncoder`, `TemporalContextModule`, `ActionEncoder`, `ActionConditionedPredictor`, `WorldModel` with stop-gradient EMA target encoder, `M2SequenceBatch`, `ReplaySequenceSampler`, `M2Trainer`, atomic checkpointing, VICReg/collapse diagnostics, and controlled MiniGrid counterfactual dataset + evaluation reports).
- **M3 (Phase A) — Episodic memory augmentation**: Implemented (`EpisodicMemoryStore`, `MemoryRetriever` with `k0_only` retrieval and strict R1–R6 causal/split/sibling/clone guards, CPU/MPS-safe `safe_masked_softmax`, `SurpriseScorer`, `MemoryConditionedBridge`, `MemoryAugmentedWorldModel` in frozen Mode 1, `M3SequenceBatch`, `M3ReplaySampler`, `M3Trainer`, and 7-condition `m3_experiment` runner).
- **M4–M8 (Planned)**: Reward/termination/value heads & MPC planner (`M4`), CEM & ensemble uncertainty (`M5`), mechanics discovery (`M6`), Crafter transfer (`M7`), Atari & continuous drone stretch goals (`M8`).

## Documentation Index

Authoritative source documents present in this repository:
- `README.md` — setup, test commands, replay storage & masked-window contracts
- `docs/00_PROJECT_BRIEF.md` — research questions, falsifiable hypotheses, MVP scope, and success criteria
- `docs/01_ARCHITECTURE.md` — system architecture, world-model core, adapters, and milestone boundaries (authored as a reviewed M2 specification in `fix/m2-pre-m2-cleanup`)
- `docs/02_MATHEMATICAL_SPEC.md` — notation, representation, transition, and loss equations
- `docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` — Gymnasium boundary, observation/diagnostics separation, and transition metadata contract
- `docs/04_MODEL_SELECTION.md` — model capacity, component selection criteria, and proposed pilot hyperparameters (authored as a reviewed M2 specification in `fix/m2-pre-m2-cleanup`)
- `docs/05_TRAINING_AND_EVALUATION.md` — training objectives, anti-collapse diagnostics, split isolation, and evaluation protocols (authored as a reviewed M2 specification in `fix/m2-pre-m2-cleanup`)
- `docs/06_IMPLEMENTATION_PLAN.md` — milestone plan (`M0`–`M8`) and acceptance gates
- `docs/07_CODING_AGENT_RULES.md` — engineering and scientific-integrity rules for coding agents

## Replay Storage & Masked Window Padding/Masking

`EpisodeReplayStore` persists schema-validated transition metadata in `transitions.jsonl` (keyed and isolated by `(env_id, run_id, episode_id, step_id)`) and deduplicated content-addressed RGB frames (`sha256_...`) in sharded binary files under `frames/` (`shard_00000.bin`, ... indexed by `frames/index.json`):
- `storage_format="packed_zlib"` (default): offset-indexed zlib-compressed binary frame records enabling O(1) single-frame reads via bounded open file handles without parsing a ZIP archive per cache miss.
- `storage_format="mmap"`: offset-indexed uncompressed binary shards read via bounded `mmap` mappings for zero-decompression training throughput.
- Read-only fallback is retained for legacy `shard_XXXXX.npz` and single-file `frames.npz` archives (on save, legacy `frames.npz` is backed up under `backups/legacy_migration_*` when `backup=True`, migrated into `frames/`, and unlinked once committed). Calling `save()` on an existing directory without `load()` raises `FileExistsError` by default (`mode="error"`), while `mode="append"` safely merges new non-colliding records and `mode="overwrite"` stages the complete replacement under `.staging_*` first before atomically swapping live artifacts (moving prior live data to `backups/overwrite_*` when `backup=True` or rolling back on failure, and safely resetting an uncommitted directory if an external `SIGKILL` interrupted an initial `save()` between `frames/index.json` and `transitions.jsonl`). Failed initial/append saves roll back newly written shards and preserve `_pending_frames`; `load()`, `save()`, and `cleanup_staging()` clean up stale `.staging_*` and `.rollback_*` directories and orphaned unreferenced initial shards. All writes use temp files + `fsync` + `os.replace`.

Window indexing links transitions by `(env_id, run_id, episode_id)` sorted by `step_id` and verified with `next_obs_frame_id == obs_frame_id`, iterating logical streams in canonical sorted `(env_id, run_id, episode_id)` order so window construction and seeded sampling are 100% invariant to episode insertion order. Missing-`step_id` gaps, `terminated=True`, `truncated=True`, and `next_obs_frame_id != obs_frame_id` split contiguous chains so windows never cross gaps or episode boundaries.

Train/validation episode isolation and multi-run split safety:
- Composite episode keys `EpisodeKey = tuple[str, str, int]` (`(env_id, run_id, episode_id)`, exported from `acwl.data`) uniquely identify episodes across multiple runs and environments even when each `run_id` numbers `episode_id` from `0`.
- For multi-run or multi-env stores, use `train_val_episode_key_split(val_fraction=..., seed=..., env_id=..., run_id=...)` to obtain deterministic disjoint `(EpisodeKey, ...)` tuples, and filter sampling/streaming with `episode_keys` / `exclude_episode_keys` on `valid_window_starts`, `sample_windows`, `sample_masked_windows`, and `iter_transitions`.
- `train_val_episode_split(val_fraction=..., seed=..., env_id=..., run_id=...)` (paired with `episode_ids` / `exclude_episode_ids`) is restricted to single-stream `(env_id, run_id)` selections and raises `ValueError` if multiple `(env_id, run_id)` streams match, preventing identical `episode_id` values from different runs/envs from colliding or leaking across splits.

For episodes shorter than `window_size`, gapped segments, or trailing segments near episode boundaries, `get_masked_window(start, window_size)` and `sample_masked_windows(window_size, batch_size, rng, ...)` return `MaskedWindow` / `MaskedWindowBatch` (retaining `action_repeats`, `goal`/`goals`, `env_id`, `run_id`, `episode_id`, and `step_ids`) without crossing episode boundaries, gaps, or mixing distinct observation resolutions:
- Valid contiguous steps starting at `start` (length `1 <= L <= window_size`) occupy indices `0 .. L-1` with `valid_mask[..., :L] = True`.
- Remaining tail positions `L .. window_size - 1` are **right-padded** with:
  - `obs_rgb`, `next_obs_rgb`: `0` (`uint8`, shape `(..., window_size, H, W, 3)`)
  - `action_tokens`, `action_repeats`: `0` (`int64`, shape `(..., window_size)`)
  - `step_ids`: `-1` (`int64`, shape `(..., window_size)`)
  - `rewards`: `0.0` (`float32`, shape `(..., window_size)`)
  - `terminated`, `truncated`, `valid_mask`: `False` (`bool`, shape `(..., window_size)`)
  - `goals` / `step_goals`: `None`
- `sampling_mode`:
  - `"full_or_episode_start"` (default): samples full-length windows `[0 .. L-W]` for contiguous chains with `L >= W` and `[0]` for `L < W` (for `L >= W`, terminal/truncated transitions appear at `t = W - 1` rather than `t = 0`, so training losses should aggregate over all `valid_mask` positions).
  - `"episode_uniform"`: groups contiguous chains by logical episode `(env_id, run_id, episode_id)` first so gapped episodes do not gain extra weight, samples an episode uniformly, and picks uniformly from its `[0 .. max(0, L-W)]` chain starts.
  - `"episode_uniform_all_starts"`: samples a logical episode uniformly, then samples any transition start `0 .. L-1` uniformly so terminal/truncated steps also appear at `t = 0` (with `valid_mask` masking right-padded positions).
  - `"uniform_transition"`: samples uniformly across all filtered transition indices (including trailing sub-window tails and terminal/truncated transitions at `t = 0`).

## Setup

```bash
uv sync
```

## Run Tests

```bash
uv run pytest
```
