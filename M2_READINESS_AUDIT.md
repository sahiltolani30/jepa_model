# Independent M2 Data-Readiness Audit

- **Target branch:** `fix/m2-data-readiness`
- **Target commit:** `c9ec189013f8c4082db486b926654aa8bd948305`
- **Audit mode:** Read-only code inspection and empirical verification (no source or test files modified)
- **Test suite executed:** `.venv/bin/pytest -v -o addopts=""` -> **45 passed in 0.54s**

---

## 1. Executive Summary & Audit Verification Matrix

| Area | Verification Result | Notes |
|---|---|---|
| 1. Code & test inspection | Verified | Inspected `src/acwl/`, `schemas/`, `configs/`, `README.md`, and all 5 test modules. |
| 2. Persistence, append, overwrite, backup, crash recovery | **Partial / Defect Found** | `mode="error"`, `mode="append"`, `backups/`, and mid-append crash recovery work; **initial-save crash between shard write and `index.json` wedges the directory**, and **`mode="overwrite"` deletes live files before writing replacements** (see Finding C1). |
| 3. Episode, env, missing-`step_id`, terminal boundaries | Verified | `valid_window_starts`, `get_window`, `get_masked_window`, `sample_windows`, and `sample_masked_windows` never cross `(env_id, run_id, episode_id)`, missing `step_id` gaps, `terminated=True`, `truncated=True`, or `next_obs_frame_id != obs_frame_id`. |
| 4. Interleaved & out-of-order transitions | **Verified with Caveat** | Contiguous chains and window contents are reconstructed accurately regardless of insertion order; however, `_filtered_chains` iterates in dict insertion order, altering seeded RNG draw sequences across differently ordered episode insertions (see Finding M3). |
| 5. Metadata preservation | Verified | `action_repeat`, `goal`/`goals`/`step_goals`, `env_id`, `run_id`, `episode_id`, and `step_id` are preserved through `save()`, `load()`, `get_masked_window()`, and `sample_masked_windows()`. |
| 6. `iter_transitions()` bounded-memory streaming | Verified | Streaming 600 transitions of `160x160x3` RGB frames (`~45 MB` raw) with `max_cached_frames=16` used `1.44 MB` current / `1.65 MB` peak Python heap and kept `cached_frame_count == 16`. |
| 7. Wrapper ordering & autoreset final obs | Verified | `CapturePreResetWrapper` detects outer misordering via `final_observation`/`final_info`, never overwrites existing `final_rgb`, and preserves pre-reset RGB & diagnostics across same-step autoreset. |
| 8. Strict `action_native` validation | **Verified with Defect** | Rejects `bool`, `np.bool_`, `float`, fractional scalars/arrays, `NaN`, `Inf`, and empty arrays at construction; however, `TransitionRecord` stores caller `list`/`ndarray` without copying, allowing post-init mutation (see Finding M2). |
| 9. Storage benchmarks (with save time) | Verified | Reproduced on 1,501 unique `160x160x3` frames (`109.94 MB` raw), 1,500 transitions, `LRU=64` (details in Section 5). |
| 10. Crash/interruption & restart recovery | **Defect Found** | Mid-append crash recovers pre-crash committed state (`len=1`); initial-save crash on `index.json` and overwrite crash after `rmtree` leave the live store un-loadable (see Finding C1). |

---

## 2. Detailed Findings

### Critical Issues

#### Finding C1 — Non-atomic `overwrite` pre-deletion and wedged initial-`save()` crash state
- **Severity:** Critical
- **Exact file and function:** `src/acwl/data/storage.py` — `EpisodeReplayStore.save`
- **Reproduction steps:**
  1. **Case A (Initial save crash):** Construct `s1 = EpisodeReplayStore(d_init)`, add 1 transition, and inject `OSError` inside `os.replace` when `dst.name == "index.json"`. Then attempt `s1.save()`, `s1.save(mode="append")`, or `EpisodeReplayStore.load(d_init)`.
  2. **Case C (Overwrite crash):** Save 1 transition to `d_ow`, create a new `so2 = EpisodeReplayStore(d_ow)`, add 1 transition, and inject `OSError` inside `os.replace` when `"shard_" in dst.name` during `so2.save(mode="overwrite", backup=True)`. Then call `EpisodeReplayStore.load(d_ow)`.
- **Expected behavior:**
  - An interrupted initial `save()` should leave the store recoverable on retry without losing `_pending_frames` or wedging the directory.
  - `save(mode="overwrite")` should never destroy the live `transitions.jsonl` / `frames/` before replacement files are staged and ready to swap atomically.
- **Actual behavior (empirically observed):**
  - **Case A:** `s1.save()` had already written `frames/shard_00000.bin` and cleared `self._pending_frames` before `index.json` failed. Subsequent recovery attempts all failed:
    - `s1.save()` -> `FileExistsError: Replay store already exists ...`
    - `s1.save(mode="append")` -> `FileNotFoundError: Replay transitions file not found ...`
    - `EpisodeReplayStore.load(d_init)` -> `FileNotFoundError: Replay transitions file not found ...`
  - **Case C:** `so2.save(mode="overwrite")` deleted `transitions.jsonl` and `frames/` before writing the new shard. After the simulated crash, `EpisodeReplayStore.load(d_ow)` failed with `FileNotFoundError` (data remained recoverable only manually from `backups/overwrite_*`, or permanently lost if `backup=False`).
  - *(Note: **Case B**, a simulated crash between `index.json` and `transitions.jsonl` during append, did recover cleanly to the pre-crash committed transition on `load()`, leaving only an unreferenced shard.)*
- **Recommended correction:**
  1. Do not clear `self._pending_frames` until after `index.json` and `transitions.jsonl` have both been committed; if `index.json` or `transitions.jsonl` is absent on `save()`, allow `is_owner_of_disk` (or rollback/cleanup of newly written shards on exception) to complete the write.
  2. For `mode="overwrite"`, build the new `frames/` and `transitions.jsonl` inside a staging directory first, move the old data to `backups/` (or staging backup), and swap into place so a crash mid-shard-write never leaves the live directory empty.

---

### Major Issues

#### Finding M1 — No train/validation episode split filter in `EpisodeReplayStore` sampling APIs
- **Severity:** Major
- **Exact file and function:** `src/acwl/data/storage.py` — `EpisodeReplayStore._filtered_chains`, `EpisodeReplayStore.sample_windows`, `EpisodeReplayStore.sample_masked_windows`
- **Reproduction steps:** Store episodes `0..4` in a single `EpisodeReplayStore` and attempt to sample training batches restricted to `episode_id in {0, 1, 2}` while holding out `{3, 4}` for validation.
- **Expected behavior:** Training and validation samplers must be able to restrict sampling to disjoint episode sets (per `03_ENVIRONMENT_AND_DATA_CONTRACT.md` §10: "checks no train/test episode overlap").
- **Actual behavior:** `sample_windows` and `sample_masked_windows` only accept `env_id`, `run_id`, and `obs_shape`. There is no `episode_ids` / `exclude_episode_ids` filter, so a shared replay store cannot enforce train/validation episode isolation during sampling.
- **Recommended correction:** Add `episode_ids: set[int] | Sequence[int] | None = None` (or a `split_episodes(...)` / `Subset` helper) to `_filtered_chains`, `valid_window_starts`, `sample_windows`, and `sample_masked_windows`, and update `_window_cache` keys accordingly.

#### Finding M2 — `TransitionRecord.action_native` retains a mutable reference to caller `list`/`ndarray`
- **Severity:** Major
- **Exact file and function:** `src/acwl/contracts/types.py` — `_validate_and_serialize_action_native` and `TransitionRecord.__post_init__`
- **Reproduction steps:**
  ```python
  lst = [1, 2]
  rec = TransitionRecord(..., action_native=lst, ...)
  lst[0] = True
  rec.metadata_dict()
  ```
- **Expected behavior:** `TransitionRecord` is `frozen=True`; mutating caller inputs after construction should not alter or invalidate `rec.action_native`.
- **Actual behavior (empirically observed):** `_validate_and_serialize_action_native(self.action_native)` validates `lst` and discards the return value, leaving the mutable `lst` on `self.action_native`. Post-init mutation `lst[0] = True` broke `rec.metadata_dict()` with `TypeError: action_native[0] must be an integer, got bool`.
- **Recommended correction:** Assign an immutable copy (`tuple` or normalized `int` / read-only `int64` `np.ndarray` or frozen `list` copy) in `TransitionRecord.__post_init__` via `object.__setattr__`.

#### Finding M3 — Seeded `sample_masked_windows` output depends on episode insertion order
- **Severity:** Major
- **Exact file and function:** `src/acwl/data/storage.py` — `EpisodeReplayStore._filtered_chains` and `EpisodeReplayStore.sample_masked_windows`
- **Reproduction steps:** Create two `EpisodeReplayStore`s with the exact same 2 episodes (`ep 0` and `ep 1`), inserting `ep0` then `ep1` into `s1` and `ep1` then `ep0` into `s2`. Call `sample_masked_windows(2, 6, np.random.default_rng(123))` on both.
- **Expected behavior:** Fixed-seed sampling over identical logical episodes should be invariant to the insertion order of episodes in the store.
- **Actual behavior (empirically observed):** `b1.episode_ids` was `[0, 1, 1, 0, 1, 0]` while `b2.episode_ids` was `[1, 0, 0, 1, 0, 1]` because `_filtered_chains` iterates `self._episode_chains.items()` in dict insertion order.
- **Recommended correction:** Iterate `sorted(self._episode_chains.keys())` in `_filtered_chains` so chain order is canonical `(env_id, run_id, episode_id)`.

#### Finding M4 — Gap-split episodes get multiplied episode weight and terminal steps are excluded from `t=0`
- **Severity:** Major
- **Exact file and function:** `src/acwl/data/storage.py` — `EpisodeReplayStore.sample_masked_windows`
- **Reproduction steps:** Insert episode 0 with steps `0, 1, 2, 4` (missing `step_id=3`) and episode 1 with steps `0, 1`. Call `sample_masked_windows(window_size=3, ..., sampling_mode="episode_uniform")`.
- **Expected behavior:** Each logical episode should carry equal weight in `episode_uniform`, and callers should understand how terminal steps at `L-1` appear in sampled windows.
- **Actual behavior (empirically observed):** Because missing `step_id=3` splits episode 0 into two chains (`[0, 1, 2]` and `[4]`), `episode_uniform` treats `episode 0` as two separate chains (2× episode weight). Additionally, in both `full_or_episode_start` and `episode_uniform`, for `L >= W` only starts `0 .. L-W` are sampled, so the final `W-1` transitions (including the terminal/reward transition at `L-1`) never appear at index `t=0` of a window.
- **Recommended correction:** In `episode_uniform`, group chains by `(env_id, run_id, episode_id)` before sampling an episode, and document clearly that `full_or_episode_start` / `episode_uniform` place terminal transitions at `t > 0` (`t = W-1` for `L >= W`) so M2 losses should evaluate over all `valid_mask` positions rather than `t=0` alone.

#### Finding M5 — Tautological future-observation assertion in `test_leakage_audit.py`
- **Severity:** Major
- **Exact file and function:** `tests/test_leakage_audit.py` — `test_episode_split_and_no_future_observation_access` (lines 229–233)
- **Reproduction steps:** Read lines 229–233 of `tests/test_leakage_audit.py`.
- **Expected behavior:** Test should verify empirically that runtime observations at step `t` cannot depend on or expose future observations `o_(t+k)` or actions `a_(t+k)`, and that train/val episode splits do not overlap when sampling.
- **Actual behavior:** The loop executes `for _ in store.iter_transitions(): assert "next_obs" not in ALLOWED_OBSERVATION_FIELDS; assert "future_obs" not in ALLOWED_OBSERVATION_FIELDS`, which checks a constant global `frozenset` without inspecting the yielded `TransitionRecord` or testing causal future-step invariance.
- **Recommended correction:** Replace with a causal invariance test comparing `Adapter.step()` observations at prefix steps `0..t` across two identically seeded runs whose actions diverge after step `t`, plus verifying `AgentObservation` field isolation on actual yielded records.

#### Finding M6 — `MiniGridPixelAdapter` silently ignores `max_steps`/`env_kwargs` when `env` is injected
- **Severity:** Major
- **Exact file and function:** `src/acwl/envs/minigrid_env.py` — `MiniGridPixelAdapter.__init__` (lines 58–73)
- **Reproduction steps:**
  ```python
  raw_env = gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array", max_steps=50)
  ad = MiniGridPixelAdapter(env_id="MiniGrid-Empty-5x5-v0", max_steps=5, env=raw_env)
  ```
- **Expected behavior:** Passing `max_steps=5` alongside `env=...` (or passing `env` without `render_mode="rgb_array"`, or `env_kwargs={"render_mode": "human"}`) should raise an explicit configuration error rather than silently ignoring `max_steps=5`.
- **Actual behavior (empirically observed):** Stepping `ad` 5 times produced `truncated=False` because `max_steps=5` was silently ignored when `env` was supplied. (`ToyEnvAdapter.__init__` has the same silent ignore for `grid_size`/`max_steps`/`cell_px`/`randomize_goal` when `env` is injected.)
- **Recommended correction:** Raise `ValueError` if `max_steps is not None` or `env_kwargs is not None` when `env is not None`, and verify `getattr(target_env, "render_mode", None) == "rgb_array"` (and reject `"render_mode"` inside `env_kwargs`).

---

### Minor Issues

#### Finding m1 — `_merge_disk_state_for_append` omits custom `schema_path`
- **Severity:** Minor
- **Exact file and function:** `src/acwl/data/storage.py` — `EpisodeReplayStore._merge_disk_state_for_append` (lines 678–684)
- **Reproduction steps:** Construct `EpisodeReplayStore(existing_dir, schema_path=custom_schema)` and call `save(mode="append")`.
- **Expected behavior:** Forward the store's `schema_path` / validator when loading existing records.
- **Actual behavior:** Calls `EpisodeReplayStore.load(self._root_dir, ...)` without `schema_path`, silently falling back to `_DEFAULT_SCHEMA_PATH`.
- **Recommended correction:** Store `self._schema_path = schema_path` in `__init__` and pass `schema_path=self._schema_path` in `_merge_disk_state_for_append`.

#### Finding m2 — Legacy `frames.npz` remains on disk alongside `frames/` after migration
- **Severity:** Minor
- **Exact file and function:** `src/acwl/data/storage.py` — `EpisodeReplayStore.save` (lines 815–838)
- **Reproduction steps:** Load a legacy `frames.npz` store, add a transition, call `save(backup=True)`.
- **Expected behavior:** Once backed up under `backups/legacy_migration_*` and migrated into `frames/shard_*.bin`, `frames.npz` at the store root should either be removed or clearly marked obsolete so disk usage isn't doubled.
- **Actual behavior:** Backup contains `frames.npz`, `frames/` contains migrated shards, and root `frames.npz` also remains on disk.
- **Recommended correction:** After `index.json` and `transitions.jsonl` are atomically committed during legacy migration, unlink the root `frames.npz` (since a verified copy exists in `backups/legacy_migration_*`).

#### Finding m3 — Autoreset `final_info` without `final_observation` drops `goal`
- **Severity:** Minor
- **Exact file and function:** `src/acwl/envs/base.py` — `GymnasiumPixelAdapter.step` (lines 397–418)
- **Reproduction steps:** Use a same-step autoreset wrapper that sets `info["final_info"]` and `info["final_rgb"]` without `info["final_observation"]` while `include_goal=True`.
- **Expected behavior:** Preserve the episode's `goal` on the final step observation.
- **Actual behavior:** `final_obs` is `None`, so `_extract_goal(None)` returns `None`.
- **Recommended correction:** Fall back to `final_info.get("mission")` / current episode's cached `goal` when `final_obs is None` and `include_goal=True`.

---

## 3. Missing Tests

1. **Crash-recovery & interruption tests:** No existing test simulates interrupted `save()` calls (`index.json` failure after shard write, `transitions.jsonl` failure during append, `overwrite` failure after deleting live files).
2. **Causal future-observation leakage test:** `test_episode_split_and_no_future_observation_access` checks only a static set rather than prefix invariance under divergent future actions; additionally, no test verifies `episode_ids` train/validation isolation in `EpisodeReplayStore`.
3. **Cross-episode insertion-order determinism test:** Existing interleaved test only checked `env_id="env-x"` where `ep0` appeared before `ep1`; no test checks `ep1` inserted before `ep0` under identical RNG seeds.
4. **Post-init `action_native` mutation test:** No test mutates a caller `list` or `np.ndarray` after `TransitionRecord` instantiation.
5. **Injected-env validation & `CapturePreResetWrapper(..., include_goal=True)` tests:** No test verifies `MiniGridPixelAdapter(max_steps=..., env=...)` conflict handling or `include_goal=True` across same-step autoresets.
6. **Direct `save(mode="overwrite")` on already-loaded store:** `test_save_to_existing_directory_without_load_safety_and_backups` tested `mode="overwrite"` on an un-loaded `EpisodeReplayStore(replay_dir)`, not on a `loaded = EpisodeReplayStore.load(replay_dir)` instance.

---

## 4. Weak / Partially Tautological Tests Identified

- `tests/test_leakage_audit.py::test_episode_split_and_no_future_observation_access` (lines 229–233): iterates `for _ in store.iter_transitions(): assert "next_obs" not in ALLOWED_OBSERVATION_FIELDS; assert "future_obs" not in ALLOWED_OBSERVATION_FIELDS`. Passing this assertion proves only that a module-level constant `frozenset` does not contain those two strings, not that streamed observations lack future information.

---

## 5. Independent Storage Benchmark Reproduction

Executed with an identical synthetic dataset (`1,501` unique `160x160x3 uint8` frames = `109.94 MB` raw, `1,500` transitions across `30` episodes × `50` steps, `shard_size=256`, `max_cached_frames=64`) and identical workload (`sample_masked_windows(window_size=4, batch_size=16)` × `25` batches = `400` windows = `3,200` frame reads):

| Format | Save Time | Disk Size | `load()` Time & Peak Heap (`tracemalloc`) | Sampling Time (`400 x W4`) & Peak Heap | Throughput | Cached Frames |
|---|---|---|---|---|---|---|
| `npz_shards` | `1.637s` | `83.65 MB` | `369.8 ms` (`3.97 MB`) | `9.283s` (`33.14 MB`) | **43.1 win/s** (`344.7 frames/s`) | `64` |
| `packed_zlib` | `1.363s` | `85.02 MB` | `403.4 ms` (`5.04 MB`) | `0.458s` (`32.94 MB`) | **872.7 win/s** (`6,981.4 frames/s`) | `64` |
| `mmap` | `0.126s` | `110.91 MB` | `373.1 ms` (`5.03 MB`) | `0.279s` (`32.93 MB`) | **1,432.5 win/s** (`11,459.7 frames/s`) | `64` |

Observations:
- `packed_zlib` is **20.3× faster** to sample than `npz_shards` while keeping comparable compressed disk footprint (`85.02 MB` vs `83.65 MB`) and faster save time (`1.363s` vs `1.637s`).
- `mmap` is **33.2× faster** to sample and **13.0× faster** to save (`0.126s`) at the cost of uncompressed disk footprint (`110.91 MB`).
- Lazy `load()` memory footprint (`3.97–5.04 MB` peak heap) and bounded LRU cache (`cached=64`) hold across all three formats.

---

## 6. Final Verdict

**CONDITIONALLY READY FOR M2**

M0/M1 single-stream collection, MiniGrid RGB isolation, `CapturePreResetWrapper` ordering detection, masked window metadata/padding, `iter_transitions()` bounded-memory streaming, and sharded binary/mmap I/O all pass the 45-test suite and deliver a 20×–33× sampling speedup over `.npz` shards. However, before launching long-running M2 dataset collection and training loops on shared replay directories, resolve:
1. **Finding C1**: Make `save(mode="overwrite")` stage-and-swap atomically before deleting live files and prevent partial initial `save()` failures from wedging the directory or dropping `_pending_frames`.
2. **Finding M1 & M3**: Sort `_filtered_chains` canonically by `(env_id, run_id, episode_id)` for insertion-order-independent seeded sampling, and add `episode_ids` filtering to enforce train/validation episode splits.
3. **Finding M2 & M5**: Copy/freeze `action_native` on `TransitionRecord` construction, and replace the tautological loop in `test_episode_split_and_no_future_observation_access` with a real causal future-action invariance test.
