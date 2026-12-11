# ACWL — Final Pre-M2 Cleanup Report

- **Branch:** `fix/m2-pre-m2-cleanup`
- **Base branch / commit (`fix/m2-readiness-final`):** `0aaa60f5ef2e5693dbb41cf71a531c0a1f4221f2`
- **Code, tests & docs commit:** `65e0798fbae3f969ceefa8bf875a854cf811b014` (`65e0798`, author `sahil tolani`)
- **Authoritative audit source:** `M2_FINAL_GO_NO_GO_AUDIT.md`
- **Scope constraint:** No M2 encoders, neural networks, or world-model math changes were implemented.

---

## 1. Priority 1 — Remaining Major Finding (`M-NEW-1`)

- **Files modified:** `src/acwl/envs/base.py`, `tests/test_minigrid_adapter.py`, `tests/test_leakage_audit.py`
- **Changes:**
  - `GymnasiumPixelAdapter.step()`: when `autoreset_detected=True`, `final_info` uses `dict(raw_final_info)` only when `outer_info.get("final_info")` is a `dict`; otherwise it defaults to `{}` and never falls back to post-reset `outer_info`.
  - `GymnasiumPixelAdapter._make_observation()`: caches `self._current_goal` on `reset()` and removes the `raw_obs is None` guard on final-step goal fallback, checking `info.get("mission")` / `info.get("goal")` (where `info` is `final_info`) and falling back to `self._current_goal` whenever `goal` is `None`.
- **Regression tests added:**
  - `test_minigrid_same_step_autoreset_never_leaks_outer_info_goal` (`tests/test_minigrid_adapter.py`)
  - `test_autoreset_with_include_goal_never_leaks_next_episode_mission` (`tests/test_leakage_audit.py`)
  - Covers `final_info=None`, missing `final_info`, non-dict `final_info="bad"`, RGB `np.ndarray` `final_observation`, legitimate `final_info={"mission": "pre-reset mission"}`, and `include_goal=False`.

---

## 2. Priority 2 — Multi-Run & Multi-Env Episode Splitting

- **Files modified:** `src/acwl/data/storage.py`, `src/acwl/data/__init__.py`, `tests/test_collector_and_storage.py`, `README.md`
- **Changes:**
  - Defined and exported `EpisodeKey = tuple[str, str, int]` (`(env_id, run_id, episode_id)`).
  - Added `_normalize_episode_keys` (rejecting `bool`/`np.bool_` for `episode_id`) and `episode_keys` / `exclude_episode_keys` filtering across `_filtered_episode_chains`, `_filtered_chains`, `_compute_valid_window_starts`, `valid_window_starts`, `sample_windows`, `sample_masked_windows`, and `iter_transitions`.
  - Added `EpisodeReplayStore.train_val_episode_key_split()` returning deterministic disjoint `(env_id, run_id, episode_id)` tuples across single-run and multi-run/multi-env stores.
  - Hardened `EpisodeReplayStore.train_val_episode_split()` to raise `ValueError` when multiple `(env_id, run_id)` streams match the filter, preventing silent cross-run `episode_id` collisions.
- **Regression test added:** `test_single_and_multi_run_episode_key_splitting_and_filters` (`tests/test_collector_and_storage.py`).

---

## 3. Priority 3 — Disposition of All Six Minor Findings

| Audit Minor Finding | Disposition | Evidence / Rationale |
|---|---|---|
| 1. `episode_ids` / `train_val_episode_split` collisions across multi-run stores | **Fixed** | Composite `EpisodeKey` splitting + `ValueError` guard on ambiguous multi-run `train_val_episode_split()` (`src/acwl/data/storage.py`; `test_single_and_multi_run_episode_key_splitting_and_filters`). *(Note: for `n=1` episode with `0 < val_fraction < 1`, split safely keeps the single episode in `train` and returns empty `val`, which is expected.)* |
| 2. Uncleaned `.rollback_*` dirs & external `SIGKILL` `index.json`-without-`transitions.jsonl` recovery | **Fixed / Documented** | `cleanup_staging()` now removes stale `.rollback_*` dirs alongside `.staging_*`; `mode="overwrite"` safely resets uncommitted `SIGKILL`-interrupted initial dirs while `mode="error"` preserves `FileExistsError` protection (`src/acwl/data/storage.py`; `test_minor_storage_validations_rollback_cleanup_and_sigkill_overwrite_recovery`). |
| 3. `get_window` accepted `bool` `start` | **Fixed** | Validated `start` with `_validate_positive_int(start, "start", minimum=0)` (`src/acwl/data/storage.py`; `test_minor_storage_validations_rollback_cleanup_and_sigkill_overwrite_recovery`). |
| 4. `_validate_finite_number` truncated `np.complexfloating` | **Fixed** | Explicitly rejects `complex` and `np.complexfloating` with `TypeError` (`src/acwl/contracts/types.py`; `test_finite_number_rejects_complex_and_bool_scalars`). |
| 5. `ActionSpaceSpec.action_names` list/str handling, `RandomAgent` `bool` `seed` / `include_goal`, `ToyEnvAdapter` `render_mode=None` | **Fixed** | `ActionSpaceSpec.__post_init__` rejects `str`/`bytes` and coerces sequences to `tuple[str, ...]`; `RandomAgent.__init__` validates `seed` (not `bool`, `>= 0`) and `include_goal` (`bool`); `ToyEnvAdapter.__init__` rejects explicit `render_mode != "rgb_array"` via `_has_explicit_render_mode` (`tests/test_contracts.py`, `tests/test_toy_env.py`). |
| 6. Doc hygiene (`docs/06` L128, `docs/03` §5 L66, `README.md` doc index) | **Fixed** | Updated `docs/03` §5 (`run_id`), `docs/06` L128, `docs/07`, and `README.md` Documentation Index. *(Historical scratch paths in `M2_READINESS_REMEDIATION.md` are retained as historical audit provenance.)* |

---

## 4. Priority 4 — Authoritative M2 Documentation

Created and reviewed without implementing M2 code or inventing unapproved research choices (all unfixed architectural/hyperparameter values are explicitly tagged `[PROPOSAL — requires approval before freezing]`):
- `docs/01_ARCHITECTURE.md`: shared world-model core (`E_phi`, `C_psi`, `P_rho`, `E_xi` EMA stop-gradient, `A_eta`, `F_theta`), normalized adapters (`GymnasiumPixelAdapter`, discrete-action `MiniGridPixelAdapter` as first M2 target, `ToyEnvAdapter`, deferred Crafter/Atari/Drone), `AgentObservation` vs. `PrivilegedDiagnostics` isolation, `EpisodeReplayStore` / `MaskedWindowBatch` contracts, and deferred M4+ heads/planners, M6 mechanics discovery, and M8 continuous drone control.
- `docs/04_MODEL_SELECTION.md`: compact trainable CNN vs. deferred 1B/LLM, spatial tokens `[N, D]`, discrete vs. M8 continuous action adapter, M5 ensemble disagreement deferral, and `[PROPOSAL]` pilot-tuned hyperparameters (`K`, `H`, CNN widths, `N`, `D`, `tau`, optimizer, VICReg coefficients).
- `docs/05_TRAINING_AND_EVALUATION.md`: `L_pred`, `L_1step`, `L_repr_reg` on online `g_online`, `L_world`, anti-collapse diagnostics, `EpisodeKey` train/validation isolation, `terminated` vs. `truncated` masks, M4+ `L_reward`/`L_term`/`G_t^(n)`, baselines (persistence, action-shuffled, action-order sensitivity, M4 random/PPO, M7 Crafter geo-mean), and pilot-selected thresholds.
- Updated `docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md`, `docs/06_IMPLEMENTATION_PLAN.md`, `docs/07_CODING_AGENT_RULES.md`, and `README.md` to align with the new documents.

---

## 5. Verification Results

1. **Full pytest suite** (`.venv/bin/pytest -v -o addopts=""`): **60 passed in 0.54s** (`test_collector_and_storage.py`: 19, `test_contracts.py`: 16, `test_leakage_audit.py`: 6, `test_minigrid_adapter.py`: 13, `test_toy_env.py`: 6; 0 failed, 0 skipped).
2. **Adversarial cleanup verification** (`verify_cleanup.py`): **Exit 0 (`ALL CLEANUP VERIFICATION CHECKS PASSED`)**:
   - Confirmed `M-NEW-1` fixes (`NullFinalInfo`, RGB `final_observation`, `final_info={"mission": ...}`, `include_goal=False`).
   - Confirmed multi-run `train_val_episode_key_split` & `episode_keys`/`exclude_episode_keys` disjointness and `train_val_episode_split` multi-stream `ValueError` guard.
   - Confirmed all Priority 3 minor validation/cleanup fixes, crash-recovery checks, determinism/gap/mixed-resolution checks, 50 invalid + 8 valid `action_native` checks, and `iter_transitions()` streaming memory (`packed_zlib` peak `1.60 MB`, `mmap` peak `1.52 MB`, `cached=16`).
3. **M2 Readiness Conclusion:** All Critical, Major, and Minor code/contract/documentation findings from `M2_FINAL_GO_NO_GO_AUDIT.md` are resolved and regression-tested; the discrete-action MiniGrid pipeline and authoritative M2 specifications (`docs/01`, `02`, `03`, `04`, `05`, `06`, `07`) are ready for M2 implementation upon approval of proposed pilot hyperparameters.
