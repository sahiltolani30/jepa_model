# M2 Final Cleanup Independent Audit Report

**Audit Date:** 2026-12-11
**Auditor Role:** Independent Pre-M2 Go/No-Go Reviewer
**Target Requested:** Branch `fix/m2-pre-m2-cleanup` (Code commit `65e0798fbae3f969ceefa8bf875a854cf811b014`, Report commit `4f862d0d31dc5c8379ca4c340854cf811b014`, Base `0aaa60f`)
**Actual Checked-Out State:** Branch `main` at `22f70db` (`Merge pull request #1 from sahiltolani30/fix/m2-pre-m2-cleanup`, `remotes/origin/main` at `22f70db`). `fix/m2-pre-m2-cleanup` was already merged into `main` and deleted prior to this audit; `git diff --stat 22f70db 4f862d0` is empty (the checked-out tree is byte-identical to `4f862d0`), and both `65e0798` and `4f862d0` are ancestors of `HEAD`.

---

## Executive Verdict: **GO**

- **Critical findings:** 0
- **Major findings:** 0
- **Minor findings:** 1 (`EpisodeReplayStore.get_episode` accepts `bool` arguments such as `True` without raising `TypeError`)
- **Informational notes:** 2 (merged/deleted `fix/m2-pre-m2-cleanup` branch state; unscoped `episode_ids` behavior outside `train_val_episode_split` / mock-based vs OS-`SIGKILL` crash testing)

No blockers prevent starting M2 (`Discrete` MiniGrid pixel-only world model implementation) from the audited codebase (`22f70db` / `4f862d0`).

---

## Commands Executed & Observed Outputs

1. **Git State & Diff Verification**
   ```text
   git branch -a && git status -s && git log --oneline --graph -n 10 && git diff --stat 22f70db 4f862d0 && git diff --stat 0aaa60f 65e0798 && git diff --stat 65e0798 4f862d0
   ```
   - `git status -s`: empty (clean working tree prior to writing this audit report).
   - `git branch -a`: `* main`, `remotes/origin/main` (at `22f70db`).
   - `git diff --stat 22f70db 4f862d0`: empty (code/docs/tests match `4f862d0` identically).
   - `git diff --stat 0aaa60f 65e0798`: 19 files (`+1348/-78`), containing `docs/01_ARCHITECTURE.md`, `docs/04_MODEL_SELECTION.md`, `docs/05_TRAINING_AND_EVALUATION.md`, doc/README updates, `src/acwl/envs/base.py`, `src/acwl/envs/toy_env.py`, `src/acwl/agents/random_agent.py`, `src/acwl/contracts/types.py`, `src/acwl/data/storage.py`, and tests — zero M2 neural model implementations.
   - `git diff --stat 65e0798 4f862d0`: `M2_PRE_M2_CLEANUP_REPORT.md` (`+66`).

2. **Full Pytest Suite**
   ```text
   .venv/bin/pytest -v -o addopts=""
   ```
   - **Result:** `60 passed in 0.54s` (0 failed, 0 skipped):
     - `tests/test_collector_and_storage.py`: 19 passed
     - `tests/test_contracts.py`: 16 passed
     - `tests/test_leakage_audit.py`: 6 passed
     - `tests/test_minigrid_adapter.py`: 13 passed
     - `tests/test_toy_env.py`: 6 passed

3. **Existing Cleanup Verification Script (Inspected Directly & Executed)**
   ```text
   .venv/bin/python /Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/go_no_go_audit/verify_cleanup.py
   ```
   - **Result:** Exited `0`:
     - `[pass] verify_m_new_1`
     - `[pass] verify_priority_2_multi_run_splits`
     - `[pass] verify_priority_3_minor_fixes`
     - `[check] hard-crash index-without-transitions: default->FileExistsError=True, append->FileNotFoundError=True, overwrite recovers=True`
     - `[pass] test_crash_points`
     - `[pass] test_determinism_gaps_temporal_and_resolutions`
     - `[check] iter_transitions(packed_zlib): count=600, cached=16, cur=1.37 MB, peak=1.60 MB`
     - `[check] iter_transitions(mmap): count=600, cached=16, cur=1.37 MB, peak=1.52 MB`
     - `[pass] test_streaming_memory_and_legacy_crash`
     - `[check] get_window(True, 2) raised TypeError: start must be an integer, got bool`
     - `[pass] test_extra_edge_cases`
     - `action_native checks passed (50 invalid, 8 valid)`
     - `[pass] verify_remaining_adversarial_suites`
     - `ALL CLEANUP VERIFICATION CHECKS PASSED`

4. **Independent Adversarial Audit Script**
   ```text
   .venv/bin/python /Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/final_independent_audit/independent_checks.py
   ```
   - **Result:** Exited `0`:
     - `CHECK 1 PASS: verified 10 autoreset/final_info/goal combinations`
     - `CHECK 2 PASS: composite split disjoint=True; unscoped episode_ids=[0] spans 4 streams`
     - `CHECK 3 PASS: crash-safe, mixed-res rejected, streaming 400x160x160x3 peak_heap=1.55 MB (cur=1.25 MB)`
     - `CHECK 4 PASS: immutability & validation verified; note get_episode(True) returned len=1`
     - `ALL INDEPENDENT CHECKS COMPLETED`

---

## Required Check Summary

### 1. Autoreset / `final_info` Fix (`src/acwl/envs/base.py`)
- **Verified in code:**
  - `GymnasiumPixelAdapter.step` (`src/acwl/envs/base.py:405-418`) sets `autoreset_detected = is_final_step and ("final_observation" in outer_info or "final_info" in outer_info)` and normalizes `final_info = dict(raw_final_info) if isinstance(raw_final_info, dict) else {}`, never falling back to post-reset `outer_info`.
  - `GymnasiumPixelAdapter._make_observation` (`src/acwl/envs/base.py:305-313`) extracts `goal = self._extract_goal(raw_obs)` when `include_goal=True`; if `goal is None and is_final_step`, checks `info.get("mission")`/`info.get("goal")` (`isinstance(candidate, str)`), and otherwise retains `self._current_goal` cached from `reset()` (`src/acwl/envs/base.py:356`) or prior non-autoreset steps (`src/acwl/envs/base.py:430-431`).
- **Independently reproduced:** Tested all combinations (`final_info` as `dict`, missing, `None`, non-dict `list`, paired with `final_observation` as MiniGrid `dict`, `dict` without `"mission"`, RGB `ndarray`, and `None`, all with `include_goal=True` and poisoned post-reset `outer_info["mission"]` / `outer_info["goal"]`). None leaked next-episode metadata.

### 2. `EpisodeKey` & Multi-Run Splitting (`src/acwl/data/storage.py`)
- **Verified in code:**
  - `EpisodeKey = tuple[str, str, int]` (`src/acwl/data/storage.py:37`).
  - `train_val_episode_key_split` (`src/acwl/data/storage.py:1292-1325`) deterministically shuffles and splits canonical composite `(env_id, run_id, episode_id)` keys.
  - `train_val_episode_split` (`src/acwl/data/storage.py:1327-1343`) raises `ValueError` if more than one `(env_id, run_id)` stream matches without explicit scoping.
  - `_filtered_episode_chains` (`src/acwl/data/storage.py:1345-1387`) iterates `sorted(self._episode_chains.keys())` and filters by `env_id`, `run_id`, `episode_ids`, `exclude_episode_ids`, `episode_keys`, `exclude_episode_keys`, and `obs_shape`.
- **Independently reproduced:** Verified deterministic disjoint splits across overlapping `episode_id` values (`0`, `1`) in `(env_1, run_a)`, `(env_1, run_b)`, `(env_2, run_a)`, and `(env_2, run_b)`, verified `episode_keys` / `exclude_episode_keys` sampling filters produce disjoint batch stream sets, and confirmed unscoped `train_val_episode_split` raises `ValueError`.

### 3. Storage Correctness (`src/acwl/data/storage.py`)
- **Verified in code & independently reproduced:**
  - `_save_overwrite` (`src/acwl/data/storage.py:912-1025`) builds shards, `frames/index.json`, and `transitions.jsonl` under `.staging_*`, swaps existing live files into `backups/overwrite_*` or `.rollback_*`, and rolls back on failure while cleaning staging artifacts in `finally`.
  - `save` (`src/acwl/data/storage.py:1027-1178`) runs `cleanup_staging()`, blocks accidental overwrite with `FileExistsError` under `mode="error"`, merges disk state on `mode="append"`, handles legacy `frames.npz` migration backup + unlink once committed, and rolls back `index.json`/new shards on write error.
  - Crash simulations via mocked `os.replace` confirmed 0 data loss and no leftover `.tmp`, `.staging_*`, or `.rollback_*` directories across append and overwrite failures.
  - Mixed observation resolutions raised `ValueError` on sampling.
  - Bounded streaming via `iter_transitions()` over 400 `160x160x3` frames ran with `cached_frame_count == 16` and `1.55 MB` peak traced heap (`verify_cleanup.py` also measured `1.60 MB` for `packed_zlib` and `1.52 MB` for `mmap` over 600 frames).

### 4. Contracts & Validation (`src/acwl/contracts/types.py`, `src/acwl/agents/random_agent.py`, `src/acwl/envs/toy_env.py`)
- **Verified in code & independently reproduced:**
  - `_validate_finite_number` (`src/acwl/contracts/types.py:39-52`) rejects `bool`, `np.bool_`, `complex`, and `np.complexfloating`.
  - `_validate_and_serialize_action_native` (`src/acwl/contracts/types.py:55-124`) rejects `bool`, `np.bool_`, floats, complex values, non-finite values, non-integer dtypes, `>1D` arrays, and empty containers.
  - `ActionSpaceSpec.__post_init__` (`src/acwl/contracts/types.py:243-266`) rejects `str`/`bytes` and non-`Sequence` `action_names` and coerces elements to `tuple`. `to_native` and `to_token` (`src/acwl/contracts/types.py:287-315`) accept `int`/`np.integer` and reject `bool`, `np.bool_`, `float`, and `complex`.
  - `TransitionRecord.__post_init__` (`src/acwl/contracts/types.py:379-385`) stores immutable `int` or `tuple[int, ...]` for `action_native`, preventing caller mutation of source `list` or `np.ndarray` objects from altering stored records.
  - `RandomAgent.__init__` (`src/acwl/agents/random_agent.py:25-33`) validates integer non-bool `seed >= 0` and `bool` `include_goal`.
  - `_has_explicit_render_mode` and `ToyEnvAdapter.__init__` (`src/acwl/envs/toy_env.py:159-207`) detect explicit `render_mode` across wrapper stacks and reject mismatched `render_mode != "rgb_array"` or conflicting kwargs.
  - `EpisodeReplayStore.get_window` (`src/acwl/data/storage.py:1517-1527`) validates `start` via `_validate_positive_int(start, "start", minimum=0)`, rejecting `bool` (`True`).

### 5. New M2 Documentation (`docs/01_ARCHITECTURE.md`, `docs/04_MODEL_SELECTION.md`, `docs/05_TRAINING_AND_EVALUATION.md`)
- **Cross-checked against `docs/02_MATHEMATICAL_SPEC.md`, `docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md`, `docs/06_IMPLEMENTATION_PLAN.md`, `docs/07_CODING_AGENT_RULES.md`, `README.md`, and code:**
  - Equations and symbols (`E_phi`, `E_xi`, `C_psi`, `P_rho`, `A_eta`, `F_theta`, `L_pred`, `L_1step`, `L_repr_reg`, `L_world`, `R_omega`, `T_chi`, `V_omega`, `G_t^(n)`) in `docs/01_ARCHITECTURE.md` and `docs/05_TRAINING_AND_EVALUATION.md` align with `docs/02_MATHEMATICAL_SPEC.md`.
  - Storage/environment interfaces referenced in docs (`EpisodeKey`, `train_val_episode_key_split`, `MaskedWindowBatch`, `AgentObservation`, `MiniGridPixelAdapter`) match the actual codebase names and signatures.
  - Unfrozen pilot architectural/hyperparameter defaults are explicitly tagged with `[PROPOSAL — requires approval before freezing]` in `docs/01_ARCHITECTURE.md` (lines 5, 109, 131), `docs/04_MODEL_SELECTION.md` (Sections 3–4), `docs/05_TRAINING_AND_EVALUATION.md` (Section 6), and cross-referenced in `docs/07_CODING_AGENT_RULES.md` (line 17).
  - Scope clearly keeps `Discrete` pixel-only MiniGrid as the M2 target and marks reward/termination/value heads (`M4`), CEM/uncertainty (`M5`), object slots (`M6`), Crafter (`M7`), and Atari/drone (`M8`) as deferred.

### 6. Cleanup Verification Script Inspection (`verify_cleanup.py`)
- Inspected all 358 lines of `/Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/go_no_go_audit/verify_cleanup.py`:
  - Genuinely tests missing/`None` `final_info` + `ndarray` `final_observation`, composite `EpisodeKey` splits and filtering, custom `schema_path` append preservation, JSON `NaN`/`Infinity` rejection in `iter_transitions`, simulated `SIGKILL` index-without-transitions behavior, crash injection during append/overwrite, deterministic sampling independent of insertion order, mixed-resolution errors, bounded streaming RAM (`packed_zlib` and `mmap`), `get_window(True, 2)`, and 50 invalid / 8 valid `action_native` inputs.
  - Note: relies on monkeypatched `os.replace`/file error injection rather than OS-level `kill -9` subprocess termination, and does not itself check `EpisodeReplayStore.get_episode(bool)` or unscoped `valid_window_starts(episode_ids=[...])` across multiple runs.

---

## Findings by Severity

### Critical Findings
None.

### Major Findings
None.

### Minor Findings

1. **`EpisodeReplayStore.get_episode` accepts boolean `episode_id` values (`bool`)**
   - **Location:** `src/acwl/data/storage.py:1264-1290` (`EpisodeReplayStore.get_episode`)
   - **Observed Behavior:** Unlike `get_window` (`src/acwl/data/storage.py:1525`), `get_episode` compares `key[2] == episode_id` without validating `_validate_positive_int(episode_id, "episode_id", minimum=0)`.
   - **Reproduced Evidence:** In `independent_checks.py` Check 4, calling `sg.get_episode(True)` on a store containing `episode_id=1` returned `[TransitionRecord(...)]` (`len=1`) instead of raising `TypeError`.
   - **Risk / M2 Impact:** Low (primarily an API contract inconsistency with strict non-bool integer validation elsewhere; does not corrupt training windows or splits). Can be fixed cleanly in a routine follow-up without blocking M2.

### Informational Notes

1. **Requested branch `fix/m2-pre-m2-cleanup` already merged to `main` and deleted**
   - **Location:** Git repository (`HEAD` on `main` at `22f70db`)
   - **Observed Behavior:** `fix/m2-pre-m2-cleanup` (`4f862d0`) was merged into `main` via PR #1 (`22f70db`) and deleted locally and on `origin`. `git diff --stat 22f70db 4f862d0` confirms zero file differences between `main` (`22f70db`) and report commit `4f862d0`.
2. **Unscoped `episode_ids` filter spans streams outside `train_val_episode_split`**
   - **Location:** `src/acwl/data/storage.py:1345-1387` (`_filtered_episode_chains`)
   - **Observed Behavior:** Passing unscoped `episode_ids=[0]` (without `env_id`/`run_id` or `episode_keys`) to `valid_window_starts`, `sample_windows`, `sample_masked_windows`, or `iter_transitions` includes `episode_id=0` from all `(env_id, run_id)` streams (independently confirmed in `independent_checks.py` Check 2 spanning 4 streams), whereas `train_val_episode_split` rejects multi-stream ambiguity with `ValueError`. Using `episode_keys` / `exclude_episode_keys` is unambiguous and safe; M2 data loaders should standardize on `episode_keys` from `train_val_episode_key_split`.

---

## Checks Not Performed in This Audit

- **Throughput / save-time benchmarking (`bench_storage.py`)** was not re-executed in this pass (storage correctness, crash safety, and bounded streaming memory were verified instead).
- **OS-level `SIGKILL` (`kill -9`) subprocess crash testing** during active disk writes was not run; crash recovery relied on deterministic fault injection (`os.replace` mocking) and synthetic partial-write directory states.
- **No modifications** were made to any repository source file, test file, configuration, documentation, or Git branch/commit history.
