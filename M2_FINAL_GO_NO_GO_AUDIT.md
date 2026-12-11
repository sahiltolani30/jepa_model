# ACWL — Final M2 Go/No-Go Audit

- **Branch reviewed:** `fix/m2-readiness-final`
- **Code commit:** `b89b1b1b7a86386c97a8560d6e066444f7caf265` (`b89b1b1`)
- **Report commit:** `0aaa60f5ef2e5693dbb41cf71a531c0a1f4221f2` (`0aaa60f`)
- **Audit scope:** Strict read-only inspection and empirical verification of `src/`, `tests/`, `schemas/`, `configs/`, `docs/`, `README.md`, `M2_READINESS_AUDIT.md`, `M2_READINESS_REMEDIATION.md`, and git history. Zero source files were modified.

---

## 1. Tests Actually Executed

| Command | Scope | Result |
|---|---|---|
| `.venv/bin/pytest -v -o addopts=""` | Full repository suite | **53 passed in 0.60s** (0 failed, 0 skipped) |
| `.venv/bin/pytest tests/test_collector_and_storage.py -v -o addopts=""` | Storage & collector suite | **17 passed in 0.21s** |
| `.venv/bin/pytest tests/test_contracts.py tests/test_minigrid_adapter.py tests/test_toy_env.py tests/test_leakage_audit.py -v -o addopts=""` | Contracts, adapters & leakage suite | **36 passed in 0.45s** |
| Adversarial storage script (`.../scratch/go_no_go_audit/audit_storage.py`) | Crash recovery (13 failure points), splits, ordering, gaps, terminals, streaming | **Exit 0 — ALL ADVERSARIAL STORAGE CHECKS PASSED** (`iter_transitions` 600 × `160x160x3`: `packed_zlib` peak heap `1.60 MB`, `mmap` peak heap `1.52 MB`, `cached=16`) |
| Adversarial contracts/envs script (`.../scratch/go_no_go_audit/audit_contracts_envs.py`) | 50 invalid + 8 valid `action_native`, immutability, injected envs, autoreset goal | **Exit 0** (exposed 1 Major edge-case finding in `base.py` and 4 Minor edge-case findings) |

---

## 2. Part 1 — Independent Verification of Prior Audit Findings (`M2_READINESS_AUDIT.md`)

| Audit ID | Remediation Status | Verification Evidence |
|---|---|---|
| **C1** (Crash-safe `save()`, `append`, `overwrite`, recovery) | **Fixed** (with Minor `SIGKILL` caveat) | Verified `EpisodeReplayStore.save`, `_save_overwrite`, `_merge_disk_state_for_append`, `_cleanup_orphaned_shards`, `cleanup_staging` (`src/acwl/data/storage.py:644-1088`). Simulated `OSError` across initial `save()` (`shard_00000`, `shard_00001`, `index.json`, `transitions.jsonl`), `append` (`shard_00001`, `index.json`, `transitions.jsonl`), and `overwrite` (`staged_shard`, `staged_index`, `staged_tx`, `mid_archive_frames`, `swap_frames`, `swap_tx`) all preserved the last valid dataset and recovered cleanly on retry/`load()`. |
| **M1** (Train/validation episode filtering) | **Fixed** (with Minor multi-stream caveat) | Verified `train_val_episode_split`, `episode_ids`, `exclude_episode_ids`, `_normalize_episode_ids` (`src/acwl/data/storage.py:78-94, 320-346, 1201-1380`). Disjoint train/val sampling verified across `sample_windows`, `sample_masked_windows`, and `iter_transitions`. |
| **M2** (`TransitionRecord.action_native` immutability) | **Fixed** | Verified `_validate_and_serialize_action_native` and `TransitionRecord.__post_init__` (`src/acwl/contracts/types.py:50-119, 361-367`). Normalizes inputs to immutable `int` or `tuple[int, ...]` and rejects 50 invalid `bool`/`np.bool_`/`float`/fractional/`NaN`/`Inf`/empty/nested cases. |
| **M3** (Insertion-order determinism) | **Fixed** | Verified `_filtered_episode_chains` (`src/acwl/data/storage.py:1246-1280`) iterates `sorted(self._episode_chains.keys())` and `_ensure_episode_links_clean` (`L536-558`) sorts by `step_id`. Identical seeded windows verified across ordered vs backward-interleaved insertion in all 4 `sampling_mode`s and `sample_windows`. |
| **M4** (Missing `step_id`s, weighting & terminals) | **Fixed** | Verified `episode_uniform` and `episode_uniform_all_starts` (`src/acwl/data/storage.py:1530-1632`) group chains by `(env_id, run_id, episode_id)` before sampling so gapped episodes get equal weight (~50/50 verified with 3 gaps vs 0 gaps), gaps never connect across windows, and `episode_uniform_all_starts` includes terminal/truncated steps at `t=0`. |
| **M5** (Tautological leakage test) | **Fixed** | Verified `test_episode_split_and_no_future_observation_access` (`tests/test_leakage_audit.py`) now runs `_assert_causal_prefix_invariance` on both `ToyEnvAdapter` and `MiniGridPixelAdapter` plus streamed `AgentObservation` isolation and disjoint `train_val_episode_split` checks. |
| **M6** (Injected env config validation) | **Fixed** | Verified `MiniGridPixelAdapter.__init__` (`src/acwl/envs/minigrid_env.py:58-72`) and `ToyEnvAdapter.__init__` (`src/acwl/envs/toy_env.py:175-189`) reject conflicting kwargs when `env=` is supplied, reject `render_mode` inside `env_kwargs`, and validate `render_mode`. |
| **m1** (`schema_path` on append) | **Fixed** | Verified `self._schema_path` is stored and passed in `_merge_disk_state_for_append` (`src/acwl/data/storage.py:201, 752-761`). |
| **m2** (Legacy `frames.npz` migration cleanup) | **Fixed** | Verified `backups/legacy_migration_*` is created before migration and root `frames.npz` is unlinked only after atomic commit (`src/acwl/data/storage.py:771-776, 989-992, 1082-1086`). |
| **m3** (Goal preservation on autoreset) | **Partially Fixed** | Standard partial `final_info` + `CapturePreResetWrapper` preserve `goal` via `_current_goal` / `final_info`; **however**, a Major edge-case bug remains when `final_info` is `None`/missing under `autoreset_detected=True` (Finding M-NEW-1 below). |

---

## 3. Part 2 — M2 Data-Readiness Verification

| M2 Requirement | Status | Observed Evidence |
|---|---|---|
| 1. Temporal order of observations & actions | **PASS** | `obs_rgb[t]`, `next_obs_rgb[t]`, `action_tokens[t]`, `step_ids[t]` match step-for-step regardless of insertion order (`audit_storage.py`). |
| 2. No cross-episode, cross-env, or cross-run windows | **PASS** | `_is_contiguous_pair` (`storage.py:505-514`) enforces identical `(env_id, run_id, episode_id)`, `step_id + 1`, `not terminated`, `not truncated`, and `next_obs_frame_id == obs_frame_id`. |
| 3. No future observation leakage into context inputs | **PASS** | `AgentObservation` is frozen (`rgb` read-only, `proprioception=None`), `to_model_input()` excludes metadata, and `_assert_causal_prefix_invariance` verifies prefix observations are invariant to future actions. *(Exception: Finding M-NEW-1 on `goal` under malformed `final_info=None` autoreset when `include_goal=True`.)* |
| 4. Action repeats & goal alignment | **PASS** | `MaskedWindow` / `MaskedWindowBatch` preserve per-step `action_repeats` and `goals` / `step_goals` aligned with `valid_mask` (with Finding M-NEW-1 caveat on `include_goal=True` + `final_info=None` autoreset). |
| 5. Disjoint train and validation episode sets | **PASS** | `train_val_episode_split` and `episode_ids` / `exclude_episode_ids` produce strictly disjoint windows (`0` overlap). *(See Minor finding on multi-run stores sharing `episode_id=0`.)* |
| 6. Reproducible seeded sampling | **PASS** | Identical seeds produce identical batches across repeated calls and across differently ordered episode insertions. |
| 7. Mixed observation resolutions rejected/separated | **PASS** | `_assert_uniform_resolution` raises `ValueError("Mixed observation resolutions ...")` unless filtered by `env_id`, `run_id`, or `obs_shape`. |
| 8. Bounded-memory streaming | **PASS** | `iter_transitions()` streamed 600 × `160x160x3` frames with `max_cached_frames=16`: peak Python heap `1.60 MB` (`packed_zlib`) and `1.52 MB` (`mmap`), `cached_frame_count == 16`. |
| 9. Reliable replay persistence after restart | **PASS** | Sharded `packed_zlib` and `mmap` stores reload lazily (`cached_frame_count == 0`) and survive in-process interrupted `save()`, `append`, and `overwrite` operations. |

---

## 4. Part 3 — Documentation & Roadmap Audit

1. **Unprovided docs & git history:** `git log --all --full-history --stat -- docs/` and `git rev-list --objects --all` confirm `docs/01_ARCHITECTURE.md`, `docs/04_*`, and `docs/05_TRAINING_AND_EVALUATION.md` never existed in the repository (initial commit `fa54521` contained only `00`, `02`, `03`, `06`, `07`, and `AGENT_START_PROMPT.md`). They cannot be recovered from git history. No specifications were invented to fill these gaps; `README.md` (L22–25) and `docs/07_CODING_AGENT_RULES.md` (L14–17, L42) explicitly mark them as unprovided.
2. **Continuous-action M8 vs. drone M7 roadmap check:**
   - Across all repository documents (`docs/00_PROJECT_BRIEF.md` §5 L45–51, `docs/02_MATHEMATICAL_SPEC.md` §1 & §7, `docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §9, `docs/06_IMPLEMENTATION_PLAN.md` L104–124, `M2_READINESS_REMEDIATION.md` §6 L90), **M7** is **Crafter** (discrete 17 actions) and **M8** is **Atari and drone stretch goals** (continuous-action adapter and continuous planner). No repository document schedules drone at M7.
   - **Dependency risk flagged:** `docs/02_MATHEMATICAL_SPEC.md` §7 and `docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §9 tightly couple drone control to continuous action bounds and a continuous action encoder/planner, while commit `c9ec189` narrowed `schemas/transition.schema.json` (L82–95) and `_validate_and_serialize_action_native` (`types.py:50-119`) to integer-only actions. If drone is ever pulled forward to M7 (or implemented in M8), continuous `ActionSpaceSpec`, `TransitionRecord.action_native`, and `transition.schema.json` updates are hard prerequisites.

---

## 5. Findings by Severity

### Critical Issues
- **None.**

### Major Issues

#### Finding M-NEW-1 — Post-reset `outer_info` fallback leaks next-episode `mission`/`goal` when `final_info` is `None`/missing
- **Severity:** Major
- **Exact file and function:** `src/acwl/envs/base.py` — `GymnasiumPixelAdapter._make_observation` (L306–313) and `GymnasiumPixelAdapter.step` (L408–415)
- **Reproduction steps:** Wrap an environment with `include_goal=True` in a same-step autoreset wrapper that sets `info["final_observation"] = None`, `info["final_info"] = None` (or omits `final_info`), `info["final_rgb"] = pre_reset_rgb`, and returns the next episode's `mission` in `outer_info["mission"]`.
- **Expected behavior:** On `autoreset_detected=True`, `step()` must never fall back to post-reset `outer_info` for `final_info`; `_make_observation` should preserve `self._current_goal`.
- **Actual behavior (empirically observed via `_NullFinalInfoAutoresetWrapper`):** `final_info` falls back to `outer_info` (L408–415), and `_make_observation` (`L306–313`) reads `outer_info["mission"]`, leaking the **next episode's goal** onto the ended episode's terminal observation. Additionally, `raw_obs is None` on L306 prevents `_current_goal` fallback when `final_observation` is an RGB `np.ndarray` lacking `"mission"`.
- **Recommended correction:** When `autoreset_detected=True` and `outer_info.get("final_info")` is not a `dict`, set `final_info = {}` instead of `outer_info`, and remove the `raw_obs is None` guard on `_current_goal` fallback so `self._current_goal` is always used whenever `_extract_goal(raw_obs)` returns `None` on a final autoreset step.

### Minor Issues

1. **`episode_ids` / `train_val_episode_split` do not scope by `(env_id, run_id)` across multi-run stores** (`src/acwl/data/storage.py` — `_filtered_episode_chains` L1222–1229, `train_val_episode_split` L1260–1268): Since `RolloutCollector` numbers `episode_id` from `0` per `run_id`, calling `train_val_episode_split()` or `episode_ids=(0,)` on a multi-run/multi-env store without `env_id`/`run_id` merges episode IDs across streams. Also, `n=1` episode with `0 < val_fraction < 1` returns an empty `val_eps = ()`.
2. **External `SIGKILL` (non-exception crash) between `index.json` and `transitions.jsonl` on initial `save()`** (`src/acwl/data/storage.py` — `_has_committed_store_on_disk` L653–658, `save` L974–1035): An in-process `OSError` rolls back `index.json` cleanly, whereas an OS-level `SIGKILL` leaving `frames/index.json` without `transitions.jsonl` triggers `FileExistsError` on retry `save()` until `mode="overwrite"` is used. `cleanup_staging()` (L660–672) also cleans `.staging_*` but not stale `.rollback_*` if a `SIGKILL` hits mid-swap with `backup=False`.
3. **`get_window` does not reject `bool` `start`** (`src/acwl/data/storage.py` — `EpisodeReplayStore.get_window` L1394–1403): `get_window(True, 2)` treats `True == 1` instead of raising `TypeError` (unlike `get_masked_window` at L1442).
4. **`_validate_finite_number` silently truncates `np.complexfloating`** (`src/acwl/contracts/types.py` — L38–47): `np.complex64(1+2j)` passes `isinstance(..., np.number)` and casts via `float(value)` with `ComplexWarning`.
5. **Minor constructor/hygiene edge cases:** `ActionSpaceSpec.__post_init__` (`types.py:230-248`) does not coerce `list` `action_names` to `tuple` or reject `str` (`"ab"`); `RandomAgent.__init__` (`random_agent.py:14-27`) accepts `bool` `seed` and non-`bool` `include_goal`; `ToyEnvAdapter.__init__` (`toy_env.py:184-188`) allows `render_mode=None`, deferring failure to `reset()`.
6. **Doc hygiene (`docs/06_IMPLEMENTATION_PLAN.md` L128, `docs/03` §5 L66, `M2_READINESS_REMEDIATION.md` L45/L59):** `06` L128 still references `docs 00, 01, 03, 06 and 07`; `03` §5 omits `run_id` from the bullet list despite `schemas/transition.schema.json` requiring `run_id`; `M2_READINESS_REMEDIATION.md` cites local scratch script paths outside the git repo.

---

## 6. Unverified Claims & Remaining Risks

- **Unverified in this audit pass:** The `1,501`-frame benchmark (`bench_storage.py`) was not re-executed by `storage-auditor` during this final pass (its `save`/`load`/sampling figures in `M2_READINESS_REMEDIATION.md` were measured in the prior remediation verification pass on commit `b89b1b1` code, and `iter_transitions()` streaming was independently re-verified here on 600 × `160x160x3` frames).
- **Remaining risks for M2+:**
  - Single-writer store model (no multi-process file locking on concurrent writes to `root_dir`).
  - `sample_masked_windows` duplicates shared adjacent frames into `(B, W, H, W_img, 3)` for both `obs_rgb` and `next_obs_rgb`.
  - Enabling `include_goal=True` with an external same-step autoreset wrapper that sets `final_info=None` can leak the next episode's `mission` (Finding M-NEW-1).

---

## 7. Final Verdict

**CONDITIONALLY READY FOR M2**

- **Discrete goal-free MiniGrid M2 readiness:** The current discrete-action MiniGrid pipeline (`include_goal=False`, single-stream or `env_id`/`run_id`-scoped `EpisodeReplayStore`) **is ready for M2** — all 53 tests pass, crash-safe staging/recovery, bounded-memory `iter_transitions()` streaming, order-independent deterministic windowing, episode-level train/val splitting, strict `action_native` immutability, and RGB-only leakage isolation are verified.
- **Condition before goal-conditioned same-step autoreset or multi-run shared-store splitting:** Fix **Finding M-NEW-1** (`src/acwl/envs/base.py:306-313, 408-415` `outer_info` fallback on `final_info=None`) before running `include_goal=True` with same-step autoreset wrappers, and always pass explicit `env_id`/`run_id` filters (or use distinct `root_dir`s) when splitting episodes on multi-run stores.
