# ACWL — Final M2 Readiness Remediation Report

- **Branch:** `fix/m2-readiness-final`
- **Base commit (`fix/m2-data-readiness`):** `c9ec189013f8c4082db486b926654aa8bd948305`
- **Code & test remediation commit:** `b89b1b1b7a86386c97a8560d6e066444f7caf265` (`b89b1b1`, author `sahil tolani`)
- **Authoritative issue source:** `M2_READINESS_AUDIT.md` (1 Critical, 6 Major, 3 Minor findings)
- **Scope constraint:** No M2 encoders/models or world-model math changes were introduced.

---

## 1. Findings Fixed & Regression Test Mapping

| Audit ID | Priority | Implementation Summary | Regression Tests |
|---|---|---|---|
| **C1** | Priority 1 (Crash-safe persistence) | `EpisodeReplayStore.save()` in `src/acwl/data/storage.py` keeps `_pending_frames` until commit, rolls back newly created unreferenced shards / restores `index.json` on failure, cleans `.staging_*` and unreferenced orphaned shards when no committed store exists on disk, and uses full staging + backup/rollback + atomic swap in `_save_overwrite()`. | `test_crash_safe_initial_save_and_orphan_recovery`, `test_crash_safe_append_and_overwrite_and_custom_schema` (`tests/test_collector_and_storage.py`) |
| **M1** | Priority 2 (Dataset splitting) | Added `episode_ids` / `exclude_episode_ids` filtering (`_normalize_episode_ids`) to `_filtered_episode_chains`, `valid_window_starts`, `sample_windows`, `sample_masked_windows`, and `iter_transitions`, plus `train_val_episode_split(...)` in `src/acwl/data/storage.py`. | `test_episode_split_filtering_and_canonical_insertion_order` (`tests/test_collector_and_storage.py`), `test_episode_split_and_no_future_observation_access` (`tests/test_leakage_audit.py`) |
| **M2** | Priority 3 (`action_native` immutability) | `TransitionRecord.__post_init__` (`src/acwl/contracts/types.py`) normalizes `action_native` into immutable `int` or `tuple[int, ...]` via `_validate_and_serialize_action_native` while rejecting `bool`, `np.bool_`, `float`, fractional arrays, `NaN`, `Inf`, and empty inputs. | `test_transition_record_action_native_is_immutable_against_caller_mutation`, `test_transition_record_strict_validation_and_action_native_variants` (`tests/test_contracts.py`) |
| **M3** | Priority 4 (Deterministic sampling) | `_filtered_episode_chains` (`src/acwl/data/storage.py`) iterates `sorted(self._episode_chains.keys())` so seeded sampling is invariant to episode insertion order. | `test_episode_split_filtering_and_canonical_insertion_order` (`tests/test_collector_and_storage.py`) |
| **M4** | Priority 5 (Continuity, gaps & terminals) | `sampling_mode="episode_uniform"` groups contiguous chains by logical episode `(env_id, run_id, episode_id)` so gaps do not multiply episode weight; added `sampling_mode="episode_uniform_all_starts"` so terminal/truncated steps can appear at `t=0` with `valid_mask` masking padding; documented semantics in `README.md`. | `test_gap_isolation_equal_episode_weight_and_terminal_coverage` (`tests/test_collector_and_storage.py`) |
| **M5** | Priority 2 (Non-tautological leakage test) | Replaced static constant loop in `tests/test_leakage_audit.py` with `_assert_causal_prefix_invariance` (prefix invariance under divergent future actions on `ToyEnvAdapter` and `MiniGridPixelAdapter`) plus streamed `AgentObservation` isolation and train/val split disjointness checks. | `test_episode_split_and_no_future_observation_access` (`tests/test_leakage_audit.py`) |
| **M6** | Priority 6 (Injected env validation) | `MiniGridPixelAdapter.__init__` (`src/acwl/envs/minigrid_env.py`) and `ToyEnvAdapter.__init__` (`src/acwl/envs/toy_env.py`) reject conflicting kwargs when `env` is injected, forbid `render_mode` inside `env_kwargs`, and validate `render_mode == "rgb_array"`. | `test_minigrid_adapter_rejects_conflicting_env_and_invalid_render_mode` (`tests/test_minigrid_adapter.py`), `test_toy_adapter_rejects_conflicting_env_params_and_invalid_render_mode` (`tests/test_toy_env.py`) |
| **m1** | Minor | Stored `self._schema_path` and forwarded it in `_merge_disk_state_for_append` (`src/acwl/data/storage.py`). | `test_crash_safe_append_and_overwrite_and_custom_schema` (`tests/test_collector_and_storage.py`) |
| **m2** | Minor | Unlinks root `frames.npz` after backup creation (`backups/legacy_migration_*`) and atomic publication of migrated shards (`src/acwl/data/storage.py`). | `test_legacy_single_file_frames_npz_read_fallback` (`tests/test_collector_and_storage.py`) |
| **m3** | Minor | Cached `_current_goal` in `GymnasiumPixelAdapter.reset()` and fell back to `final_info` (`mission`/`goal`) or `_current_goal` on partial `final_info` autoresets (`src/acwl/envs/base.py`). | `test_minigrid_same_step_autoreset_preserves_goal_with_capture_and_partial_final_info` (`tests/test_minigrid_adapter.py`) |

---

## 2. Test Suite Results

Command:
```bash
.venv/bin/pytest -v -o addopts=""
```
Result: **`53 passed in 0.64s`** (Python 3.11.16, `pytest-9.2.0`, 0 skipped, 0 failed):
- `tests/test_collector_and_storage.py`: 17 passed
- `tests/test_contracts.py`: 12 passed
- `tests/test_leakage_audit.py`: 5 passed
- `tests/test_minigrid_adapter.py`: 12 passed
- `tests/test_toy_env.py`: 7 passed

---

## 3. Crash-Recovery, Streaming Memory & Determinism Verification

Verified independently via `/Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/independent_audit/verify_final.py` (exit code 0):
- **Initial `save()` crash on `shard_00001.bin`:** rolled back `shard_00000.bin`; retry `save()` and `EpisodeReplayStore.load()` succeeded (`len=2`).
- **Initial `save()` crash on `index.json`:** no leftover `.tmp` files; retry `save()` and `EpisodeReplayStore.load()` succeeded (`len=1`).
- **Append `save()` crash on `transitions.jsonl`:** pre-crash dataset recovered intact after restart (`len=1`, `tmp=[]`).
- **Overwrite `save(mode="overwrite")` crash on staged shard and mid-swap `transitions.jsonl`:** rolled back cleanly; live pre-crash dataset stayed intact and loadable (`len=1`, `run_id="r"`, no `.staging_*` directories left).
- **Bounded-memory streaming (`iter_transitions()`):** streaming `600` transitions of `160x160x3` RGB frames (`~45 MB` raw) with `max_cached_frames=16` measured `cur_heap=1.44 MB`, `peak_heap=1.65 MB`, `cached_frame_count=16`.
- **Canonical insertion-order determinism:** inserting `ep0+ep1` vs `ep1+ep0` with `np.random.default_rng(123)` yielded identical `episode_ids=[0, 1, 1, 0, 1, 0]` (`equal=True`).

---

## 4. Independent Storage Benchmark Reproduction

Command:
```bash
.venv/bin/python /Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/independent_audit/bench_storage.py
```
Dataset: `1,501` unique `160x160x3 uint8` frames (`109.94 MB` raw), `1,500` transitions (`30` episodes × `50` steps), `shard_size=256`, `max_cached_frames=64`, workload = `25` batches × `16` windows × `W=4` (`400` windows = `3,200` frame reads):

| Format | Save Time | Disk Size | `load()` Time & Peak Heap (`tracemalloc`) | Sample `400xW4` Time & Peak Heap | Throughput | Cached Frames |
|---|---|---|---|---|---|---|
| `npz_shards` | `1.666s` | `83.65 MB` | `367.7 ms` (`3.97 MB`) | `9.322s` (`33.15 MB`) | `42.9 win/s` (`343.3 frames/s`) | `64` |
| `packed_zlib` | `1.312s` | `85.02 MB` | `418.8 ms` (`5.04 MB`) | `0.432s` (`32.94 MB`) | `925.9 win/s` (`7,407.4 frames/s`) | `64` |
| `mmap` | `0.133s` | `110.91 MB` | `361.4 ms` (`5.03 MB`) | `0.430s` (`32.93 MB`) | `930.9 win/s` (`7,447.0 frames/s`) | `64` |

---

## 5. Changed Files (`c9ec189..b89b1b1` + reports)
- `README.md`
- `src/acwl/contracts/types.py`
- `src/acwl/data/storage.py`
- `src/acwl/envs/base.py`
- `src/acwl/envs/minigrid_env.py`
- `src/acwl/envs/toy_env.py`
- `tests/test_collector_and_storage.py`
- `tests/test_contracts.py`
- `tests/test_leakage_audit.py`
- `tests/test_minigrid_adapter.py`
- `tests/test_toy_env.py`
- `M2_READINESS_AUDIT.md`
- `M2_READINESS_REMEDIATION.md`

---

## 6. Remaining Limitations
- **Single-writer store model:** Atomic staging and `os.replace` swaps protect against single-process interruptions/crashes, but concurrent multi-process writers targeting the same `root_dir` are not coordinated by OS file locks.
- **Discrete `action_native` only (until M8):** `_validate_and_serialize_action_native` and `schemas/transition.schema.json` enforce integer actions (`int` or `tuple[int, ...]`); continuous vector actions remain deferred to M8.
- **Batch tensor duplication & M2 dependencies:** `sample_masked_windows` stacks both `obs_rgb` and `next_obs_rgb` (`(B, W, H, W_img, 3)`), scaling batch peak heap with `B * W * H * W_img * 6`; `torch` and M2 visual encoder/context modules remain intentionally unimplemented until M2 begins.
- **Unprovided upstream docs:** `docs/01_ARCHITECTURE.md`, `docs/04_*`, and `docs/05_TRAINING_AND_EVALUATION.md` remain absent from `docs/`.
