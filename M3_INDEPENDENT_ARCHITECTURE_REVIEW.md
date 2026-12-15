# ACWL — M3 Independent Architecture Review (Pre-Implementation Gate)

**Review Date:** 2026-12-15  
**Reviewer Role:** Independent Senior ML Systems Architect & Research Reviewer  
**Branch:** `feat/m2-core-world-model`  
**Base Commit:** `a320131ded760e7e8acb00c64143fc334bb8e192`  
**Reviewed Document:** [M3_MEMORY_ARCHITECTURE_DESIGN.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_MEMORY_ARCHITECTURE_DESIGN.md)  

---

## 1. Executive Verdict: **APPROVED WITH CHANGES** (Implementation Gated on Revisions R1–R5)

**Do NOT begin M3 coding until Required Corrections R1–R5 (Section 5) are resolved.**

The high-level direction — wrapping an unmodified M2 [`WorldModel`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/world_model.py#L64-L382) with a zero-initialized residual conditioning bridge, an in-episode working-memory buffer, and a bounded post-step surprise-indexed episodic store — is technically feasible and preserves M2 contracts. However, independent inspection against the actual M2 codebase uncovered **2 Critical integration/training contradictions, 4 Major representation/leakage/ablation defects, and 5 Minor flaws** that would cause M3 to either fail at integration time, silently leave working memory untrained, leak counterfactual duplicates, or conflate representation capacity with memory utility.

---

## 2. Verified Strengths

1. **Pixel-only and `PrivilegedDiagnostics` boundary preserved**
   - *Verified in source code:* [`AgentObservation.to_model_input`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/contracts/types.py#L177-L182) exposes only `rgb` (and optional external `goal`), isolating [`PrivilegedDiagnostics`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/contracts/types.py#L186-L193).
   - *Identified in design doc:* §1.2, §3.3, §4, and §9 consistently forbid privileged simulator internals in memory keys, values, and retrieval filters.
2. **Non-destructive zero-init gating preserves M2 equivalence**
   - *Identified in design doc:* §3.5 and §6 initialize residual gates `alpha_wm = 0.0` and `alpha_mem = 0.0`, guaranteeing exact identity with M2 `WorldModel` when memory is disabled or empty.
3. **Strict post-step surprise computation & `terminated` vs. `truncated` discipline**
   - *Verified in source code:* [`EnvStep`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/contracts/types.py#L204-L231) and [`TransitionRecord`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/contracts/types.py#L334-L427) separate `terminated` from `truncated`.
   - *Identified in design doc:* §3.2, §4 (`EpisodicMemoryRecord`), and §5.1 compute `pred_error_t` and `surprise_t` strictly after `o_{t+1}` arrives, preserving true MDP termination flags.
4. **Honest recognition of encoder representation drift**
   - *Identified in design doc:* §7 explicitly identifies key/delta staleness when `E_xi` moves via EMA during training and separates frozen-backbone Mode 1 from lazy-refresh Mode 2.

---

## 3. Critical and Major Architectural Problems

### Critical Finding 1 — Contradictory Integration Claim: `M2Trainer` and `M2SequenceBatch` Cannot Supply Working Memory or Retrieval Isolation Without Changes
- **Identified in design doc:** §6 line 207 states *"Existing `WorldModel`, `WorldModel.forward`, `WorldModel.ema_update`, `M2Trainer`, `ReplaySequenceSampler`, and `masked_huber_prediction_loss` remain completely intact"*, while §3.1 (`line 78`), §6 (`line 218`), and §11 (`line 287`) require both (a) earlier in-episode working-memory history `0..t-K` (`h_wm_t`) and (b) causal/split masks over `(episode_key, step_id)` during batched training.
- **Verified directly in source code:**
  - [`M2SequenceBatch`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/dataset.py#L16-L28) loads only `K` context frames (`obs_frame_id`s at `[t-K+1..t]` in [`dataset.py:214-230`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/dataset.py#L214-L230)); frames `0..t-K` and `obs_frame_id` strings are not present in `M2SequenceBatch`.
  - [`M2Trainer.train_step`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/trainer.py#L248-L255) and [`M2Trainer.evaluate`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/trainer.py#L390-L397) call `self.world_model(context_obs_hwc=..., rollout_actions=..., target_obs_hwc=..., context_actions=..., context_mask=..., action_mask=...)`, **never forwarding `episode_keys` or `step_ids`** to `world_model`.
  - Furthermore, [`M2Trainer._validate_batch`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/trainer.py#L194-L196), [`_assert_target_eval_and_frozen`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/trainer.py#L208-L217), [`_online_parameters`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/trainer.py#L219-L223), [`_apply_ema_update`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/trainer.py#L225-L235), and [`load_checkpoint`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/checkpoint.py#L218-L223) inspect top-level `world_model.action_encoder`, `world_model.target_encoder`, `world_model.online_parameters()`, and `world_model.ema_update(...)`. Meanwhile, loading an M2 checkpoint into `MemoryAugmentedWorldModel` via [`_validate_state_dict_compatibility`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/checkpoint.py#L125-L133) would immediately fail with missing/unexpected `state_dict` keys.
- **Reviewer impact:** As written, `MemoryAugmentedWorldModel` cannot train with `M2Trainer` or `ReplaySequenceSampler` while enforcing its own causal/working-memory invariants.

### Critical Finding 2 — Working Memory Lacks an Offline Batched Training Path and Precise Formulation
- **Identified in design doc:** §3.1 (`line 78`) defines `h_wm_t = sum_{j <= t-K} beta_j * Proj(pool(z_j), u_j)` using `WorkingMemorySlot` (`§4 lines 118-120`), while §6 (`line 211`) initializes `alpha_wm = 0.0`.
- **Verified directly in source code:** [`TemporalContextModule`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/encoder.py#L206-L350) already handles causal context up to `max_context_length = 32` (`pos_embed` shape `[1, 32, 1, 128]`), yet M2 configs use `K = 4`.
- **Reviewer analysis:**
  1. §3.1 and §4 leave `Proj` and `beta_j` underspecified (mixing `z_j` of shape `[N, D]` vs `WorkingMemorySlot.z_pooled` `[D]` and `action_token: int | None` with `u_j` `[D]`, and omitting how `h_wm_t` is initialized when `t < K` vs `t >= K`).
  2. There is no offline training mechanism to feed `[0..t-K]` into `M2SequenceBatch`. Without a batched pre-encoded or episode-chunked `M3SequenceBatch` / `M3Trainer`, `h_wm_t` is missing during offline training, leaving `Proj` and `alpha_wm` with zero gradient.
  3. Re-running `E_phi` over up to `64` prior frames per batch item inside `train_step` would raise compute/memory cost up to `16x` unless historical episode latents are cached or pre-encoded once under frozen `E_phi`.

### Major Finding 3 — Global Mean-Pooled `state_key` and High-Similarity Deduplication Destroy Local Preconditions
- **Identified in design doc:** §5.1–5.2 (`lines 174, 188`) form query keys and stored keys exclusively via global spatial mean pooling: `state_key = L2Norm(mean_n(E_xi(o_t)))` and `q = L2Norm(mean_n(z))`. §7 (`line 228`) triggers in-place merging/deduplication when `sim_state >= tau_dedup (0.97)`.
- **Verified directly in source code & M2 evidence:** In [`PixelEncoder`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/encoder.py#L169-L176), MiniGrid `160x160x3` produces a `10x10` spatial grid (`N = 100`). As observed in `M2_CONTROLLED_ACTION_EVALUATION.md`, M2's representations on `DoorKey-5x5` compress to `effective_rank = 2.678` on unique `s_0` states (`4.332` on `val_sampler`), because ~`80–90%` of the grid is stationary background while the agent and adjacent cell occupy only `1–4` tokens.
- **Reviewer diagnosis:** Collapsing `[100, 128]` into a single mean `[128]` smears away local preconditions (whether the cell directly in front of the agent is a closed door, a wall, a key, or empty). States with opposite transition physics (`facing closed door` vs `facing wall`) will frequently exceed `sim_state >= 0.97` and **merge/evict one another** under §7 deduplication, defeating M3's primary motivation (`static_toggle` error).

### Major Finding 4 — Target Leakage Through Counterfactual Prefix Siblings and Horizon `k` Masking
- **Identified in design doc:** §3.4 (`line 99`) excludes `episode_key == cur_ep and step_id >= cur_step`; §6 (`line 218`) calls for leave-one-out `(episode_key, step_id)` exclusion; §10.1 (`line 266`) populates `EpisodicMemoryStore` from `train_keys` before training.
- **Verified directly in source code:**
  1. In [`src/acwl/data/counterfactual.py`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/data/counterfactual.py), a single `starting_state_id` spawns **`7` distinct `EpisodeKey`s** that share identical BFS prefix frames/actions and start at identical `s_0`. Filtering only by `episode_key == cur_ep` allows branch `1` at `s_0` (or prefix step `s < m`) to retrieve **identical prefix/sibling transitions** from branches `0, 2..6` under different `episode_id`s inside `train_keys` — causing near-100% sibling leakage!
  2. In multi-step rollout (`k = 0..H-1`), an anchor at time `t` predicts `t+1 .. t+H`. Checking `step_id >= t + k` at step `k` would leak future transitions `[t..t+k-1]` of the same episode into the predictor. Exclusion must enforce `step_id >= t` (or complete `(starting_state_id, episode_key)` sibling exclusion during training).

### Major Finding 5 — Latent Domain Mismatch (`E_xi` vs `z_t` vs Unnormalized `F_theta`), Open-Loop Query Drift, and `float16` Quantization
- **Verified directly in source code:**
  - [`PixelEncoder.forward`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/encoder.py#L176) and [`ProjectionHead.forward`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/encoder.py#L203) end with `nn.LayerNorm`.
  - [`ActionConditionedPredictor.step`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/dynamics.py#L114) returns raw residual `z_hat + delta` **without `LayerNorm`**.
  - [`masked_huber_prediction_loss`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/losses.py#L199-L201) applies functional `F.layer_norm` independently to `pred` and `target` (`normalize_features=True`), meaning raw `z_hat` norm/offset is unconstrained across rollout steps `k`.
- **Identified in design doc:**
  - §4 (`line 135`) stores `state_key` from `E_xi(o_t)` while §5.1 (`lines 170, 174`) queries with `q_t` from `P_rho(C_psi(v_{t-K+1:t}))` at `k=0` and raw `z_hat_{t+k}` at `k > 0`. These three tensors (`E_xi`, `P_rho`, unnormalized `F_theta`) are not calibrated into a shared normalized metric space, degrading cosine retrieval as `k` grows.
  - §4 (`lines 139–140`) quantizes `outcome_delta_compact` to `float16` (`machine eps ~ 9.77e-4` near `1.0`). Even at `0.05` magnitude, `float16` rounding error (`~3e-5`) is non-trivial compared to M2's measured `~1e-4` counterfactual Huber margins, while `float32` for `C_ep = 4,096` adds only `~8–10 MB` of RAM.

### Major Finding 6 — Cross-Environment Gaps (`Crafter` HUD / `Atari` Non-Markovian Frames / `action_repeat` Ignored in Retrieval)
- **Verified in source code:** [`EnvStep.action_repeat`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/contracts/types.py#L212) and [`TransitionRecord.action_repeat`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/contracts/types.py#L350) record repeat duration; `docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §7–§8 defines `Crafter` (`64x64x3`, `17` actions, status HUD) and `Atari` (`action_repeat`, frame skip/flicker).
- **Identified in design doc:**
  1. Single-frame `state_key = L2Norm(mean_n(E_xi(o_t)))` (§4 `line 135`) lacks temporal context. In Atari (ball velocity, blinking sprites), two identical single frames `o_t` have opposite future dynamics; keys must come from causal context `z_t` (`C_psi`) or explicitly document single-frame limitation.
  2. In Crafter `64x64x3`, the bottom pixel rows encode inventory/health HUD, so global mean pooling and `2x2` quadrant pooling conflate inventory state with terrain; moreover, `sim_action` (§5.2) never conditions on `action_repeat` despite §9 (`line 254`) storing it in `EpisodicMemoryRecord`.

### Major Finding 7 — Uncontrolled Capacity & Confounded Ablation Design (§10.2)
- **Identified in design doc:** §10.2 proposes `no_memory`, `working_memory_only`, `episodic_uniform_no_surprise`, `episodic_surprise_prioritized`, and `retrieval_shuffled_control`.
- **Reviewer flaws identified:**
  1. **`no_memory` vs. extra bridge capacity confound:** Freezing M2 `F_theta` and adding trainable `MemoryConditionedBridge` (`CrossAttn` + `MLP_bridge`) improves fit on `F_theta` errors *even if retrieved memory is ignored or zeroed*. Without a **`zeroed_memory_bridge`** ablation (identical bridge parameters with `outcome_deltas = 0`), improvement cannot be attributed to retrieved memory!
  2. **Lack of `TemporalContextModule(K=16/32)` control:** Because `TemporalContextModule` (`encoder.py:212`) already supports `max_context_length = 32` without new modules, `working_memory_only` must be benchmarked against M2 with `K = 16` or `K = 32` on delayed-cue tasks (`lag <= 32`) before claiming working memory beats simply raising `K`.
  3. **Leaky `retrieval_shuffled_control`:** Shuffling only `outcome_deltas` while leaving `weights`, `valid_mask`, and `max_similarity` (`g_conf`) unshuffled leaks true state-action confidence; additionally, an **`action_mismatch_retrieval`** ablation (retrieve real memory from similar `s_t` under wrong `a' != a_t`) is missing.

---

## 4. Minor Issues

1. **Unbounded or uncalibrated `sim_floor = 0.50` (`§5.2 line 191`):** Against M2's collapsed `effective_rank = 2.68–4.33`, unrelated states routinely share cosine similarity `> 0.70`, rendering a `0.50` floor inactive.
2. **Stale `action_embed_ref` storage (`§4 line 137`):** Caching `A_eta(a_t)` inside every record goes stale if `A_eta` is fine-tuned and wastes space; looking up `A_eta(action_token)` live is exact and sub-millisecond for `7–17` discrete actions.
3. **Missing `obs_frame_id` in `M2SequenceBatch` (`§4` vs `dataset.py:16-29`):** Mode-2 lazy re-encoding (`§7 line 230`) requires `EpisodeReplayStore.get_frame(obs_frame_id)` across `4,096` entries (exceeding `max_cached_frames = 512` at [`storage.py:268`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/data/storage.py#L268)), risking I/O stalls unless amortized (`<= 64` refreshes/step).
4. **Inconsistent checkpoint handling (`§6 line 220`):** Assumes `save_checkpoint`/`load_checkpoint` work unchanged, overlooking strict key-set checking at [`checkpoint.py:125-133`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/checkpoint.py#L125-L133).
5. **Unbounded `w_surp` interaction with noisy/stochastic transitions (`§5.2 line 193`):** High-surprise prioritization can lock onto genuinely stochastic/unpredictable transitions (`Atari` sticky actions, `Crafter` random enemy spawns) if `w_surp` is not paired with an irreducibility decay or utility signal.

---

## 5. Exact Required Corrections (Gate Criteria R1–R5)

| ID | Target | Exact Revision Required Before M3 Implementation |
|---|---|---|
| **R1** | `M3Trainer` & `M3SequenceBatch` (`§6`, `§10`) | Do **not** overload `M2Trainer` or `M2SequenceBatch` silently. Introduce `M3SequenceBatch` (carrying `episode_keys`, `step_ids`, `starting_state_ids` if present, and optional cached pre-step history latents) and `M3Trainer` (reusing `losses.py`, `ema.py`, `metrics.py`, `checkpoint.py`), while exposing `target_encoder`, `action_encoder`, `online_parameters()`, and `ema_update()` cleanly on `MemoryAugmentedWorldModel` plus a `load_m2_backbone(...)` loader. |
| **R2** | Spatial & Temporal Memory Keys (`§3.1`, `§4`, `§5.2`) | Replace global mean-only `state_key` with a **coarse spatial + normalized key** (e.g., flattened `L2Norm(2x2` or `4x4` pooled `LayerNorm(tokens))` of dim `4*D=512`, still `< 1 ms` for `C_ep = 4,096`) OR hybrid `(z_t_spatial_key, action_token, action_repeat)` so facing-door vs facing-wall preconditions cannot collapse into `sim >= 0.97` duplicates. Keep `outcome_delta_compact` in **`float32`** until memory profiling justifies `float16`. |
| **R3** | Leakage-Free Retrieval Masking (`§3.4`, `§6`, `§7`) | Enforce a composite exclusion mask during training/evaluation: exclude `(episode_key == cur_ep and step_id >= anchor_step_t)` **and** all sibling branches sharing `starting_state_id` (plus identical `(obs_frame_id, next_obs_frame_id, action_token)` exact clones when training on counterfactual datasets). Calibrate `sim_floor` empirically from validation negative-pair quantiles rather than hardcoding `0.50`. |
| **R4** | Normalized Query-Key Calibration (`§5.1`, `§6`) | Ensure memory keys and rollout queries share a common `LayerNorm`-ed representation space (e.g., querying `F_theta`'s `LayerNorm`-normalized latent delta against normalized `E_xi` keys), and store `working_memory` `h_wm_t` only after verifying `K = 16/32` `TemporalContextModule` is insufficient or too costly, with an explicit offline pre-encoded episode buffer for `M3Trainer`. |
| **R5** | Unconfounded Ablation Matrix (`§10.2`) | Add **`zeroed_memory_bridge`** (identical `MemoryConditionedBridge` weights, `R = 0`), **`action_mismatch_retrieval`** (same state, wrong action `a' != a`), and **`m2_long_context_K16`** (`TemporalContextModule` control), and shuffle `(outcome_deltas, weights, valid_mask, max_similarity)` jointly in `retrieval_shuffled_control`. |

---

## 6. Revised Architectural Adjustments

1. **Preserve M2 unmodified; add explicit M3 layer alongside it:**
   - Keep `src/acwl/models/{encoder,action_encoder,dynamics,world_model}.py` and `src/acwl/training/{trainer,dataset,losses}.py` untouched.
   - Add `src/acwl/training/m3_dataset.py` (`M3SequenceBatch`, `M3ReplaySampler`) and `src/acwl/training/m3_trainer.py` (`M3Trainer`) wrapping `MemoryAugmentedWorldModel` cleanly.
2. **Spatial Key (`[4, D]` flattened -> `[512]`) + Exact Discrete Action / `action_repeat` Filter:**
   - `4,096 x 512 float32` keys = `8.4 MB`; `4,096 x 4 x 128 float32` deltas = `8.4 MB`; total `< 20 MB` in `float32` without quantization loss.
3. **Working Memory Scope Clarification:**
   - Use `TemporalContextModule` (`max_context_length = 32`) directly for `<= 32` step windows, and reserve `WorkingMemoryBuffer` strictly for `> K` salient episode-level event summaries (`h_wm_t`) trained via pre-encoded episode trajectories in `M3Trainer` (never claiming `M2Trainer` trains it out of the box).

---

## 7. Prioritized M3 Implementation Sequence (After Revisions R1–R5)

1. **Priority 1 — `M3SequenceBatch`, `SurpriseScorer`, & Spatially-Preserving `EpisodicMemoryStore` (with R2, R3):**
   - Implement `float32` `2x2` spatial keys, `(starting_state_id, step_id >= t, action_repeat)` guards, diversity-preserving eviction, and automated zero-leakage counterfactual tests before adding any neural bridge.
2. **Priority 2 — `MemoryConditionedBridge`, `MemoryAugmentedWorldModel`, & `M3Trainer` (with R1, R4):**
   - Build zero-init gated bridge (`load_m2_backbone`), `zeroed_memory_bridge` equivalence tests, `LayerNorm`-aligned queries, and MPS `_accum_dtype` compatibility tests.
3. **Priority 3 — Unconfounded Controlled Counterfactual Evaluation (with R5):**
   - Test frozen M2 vs `zeroed_memory_bridge` vs `episodic_uniform` vs `episodic_surprise` vs `retrieval_shuffled_control` vs `action_mismatch_retrieval` on `M2_CONTROLLED_ACTION_EVALUATION.md`'s `80/20` split, specifically measuring `static_toggle_h1` and `distinct_outcome_top1`.
4. **Priority 4 — Long-Horizon `WorkingMemoryBuffer` vs `K=16/32` Control:**
   - Implement episode-salience `WorkingMemoryBuffer` (and cached pre-encoded `M3ReplaySampler`) and benchmark directly against `TemporalContextModule(K=16/32)` on delayed-cue MiniGrid (`key pickup -> door unlock` lag `> 16–40` steps) and future `64x64` multi-action suites.

---

## 8. Implementation Risks Summary

- **Highest Research Risk:** Extra trainable MLP capacity inside `MemoryConditionedBridge` improving loss over frozen M2 even when retrieved vectors are uninformative (`zeroed_memory_bridge` catches this immediately).
- **Highest Engineering Risk:** Sibling counterfactual leakage across identical `prefix_actions` / `s_0` branches in `counterfactual.py` inflating training/validation scores if `starting_state_id` exclusion is omitted.
- **Highest Cross-Domain Risk:** Single-frame keys failing Atari velocity cues and `2x2` pooling conflating Crafter HUD bars with map tiles; mitigating via context-based `z_t` keys or `4x4` patch keys keeps the path open without env-specific hardcoding.
