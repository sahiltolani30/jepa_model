# ACWL M3 — Memory Architecture Design V3 (Final Technical Specification)

**Status:** Final Pre-Implementation Technical Specification  
**Branch:** `feat/m2-core-world-model`  
**Frozen M2 Baseline Commit:** `a320131ded760e7e8acb00c64143fc334bb8e192`  
**Supersedes Technical Ambiguities In:** [M3_MEMORY_ARCHITECTURE_DESIGN_V2.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_MEMORY_ARCHITECTURE_DESIGN_V2.md)  

---

## Executive Summary of V3 Corrections

This V3 specification resolves the six remaining technical gaps in V2 before M3 coding begins:

1. **Unified Representation Coordinate Contract (§1):** Establishes one mathematically consistent latent space $\mathcal{S} = \text{LayerNorm}_D(\text{Im}(E_\xi)) \subset \mathbb{R}^{N \times D}$ across stored real-observation keys, real-frame `k = 0` queries (`E_xi(o_t)`), predicted rollout `k >= 1` queries (`LN(z_hat)`), stored compact outcome deltas, and cross-attention bridge inputs while preserving bit-for-bit `max_abs_diff == 0.0` M2 parity when `alpha_mem == 0`.
2. **NaN-Free Empty & All-Invalid Attention Safety (§2):** Defines an overflow/underflow-safe `safe_masked_softmax` and explicit `row_has_mem` bypass preventing `-inf` softmax `NaN`s in both forward and backward passes across CPU and Apple MPS.
3. **Strict Mode-1 Frozen Backbone in `M3 Phase A` (§3):** Enforces a completely frozen M2 backbone (`online_encoder`, `target_encoder`, `context_module`, `action_encoder`, `predictor`) during `M3 Phase A`, eliminating encoder drift and stale-key invalidation; documents exact Mode-2 refresh mechanics separately as deferred work.
4. **Reconciled Memory & Runtime Tensor Budgets (§4):** Fixes V2's arithmetic omissions with exact byte/MiB/MB breakdowns for `g_k = 2` (`26.02 MiB` persistent store) and `g_k = 4` (`50.02 MiB` persistent store), plus `~4–8 MiB` peak temporary retrieval tensors per `B = 32` step.
5. **Rigorous `action_mismatch_retrieval` Control (§5):** Defines exact wrong-action retrieval mechanics preserving `env_id`, `action_repeat`, state similarity $\ge \tau_{\text{sim}}$, causal/split/sibling isolation, and true `F_theta` action conditioning, plus a matched-validity `both_valid` diagnostic slice.
6. **Complete `M3.1–M3.4` Implementation Contract Matrix (§6):** Confirms interface, shapes, gradients, persistence, tests, and acceptance criteria for every M3 module prior to implementation.

---

## 1. Representation-Space Consistency Contract (CRITICAL)

### 1.1 Why V2 Was Inconsistent
In V2, `EpisodicMemoryRecord.state_key` was computed from `E_xi(o_t)` (`target_encoder`, which ends with [`PixelEncoder.out_norm = nn.LayerNorm(D)`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/encoder.py#L119)), whereas rollout queries used `z_t = P_rho(C_psi(E_phi(o_{t-K+1:t}), ...))` at `k = 0` and unnormalized [`ActionConditionedPredictor.step`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/dynamics.py#L114) residuals `z_hat + delta` at `k >= 1`. Even when the same `F.layer_norm` operator is applied to two different network outputs, `LayerNorm` alone guarantees only zero mean and unit variance per token—it does **not** align distinct feature coordinate bases unless both modules are trained to map into the same basis.

### 1.2 Single Canonical Metric Space ($\mathcal{S}$)
All M3 memory keys, queries, and stored outcome deltas operate in **$\mathcal{S}$, the `LayerNorm`-normalized frozen `target_encoder` space**:
$$\phi_{\mathcal{S}}(x) \triangleq \text{LayerNorm}_D(x) \in \mathbb{R}^{B \times N \times D}$$
where target representations of real observations are $\tilde{z}^{\text{target}}_t = \text{LayerNorm}_D(E_\xi(o_t)) \in \mathcal{S}$ — the **exact target space M2 already minimizes Huber loss against** in [`masked_huber_prediction_loss`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/losses.py#L199-L203) (`normalize_features=True`).

Define one shared stateless spatial key projection operator `project_spatial_key(tokens, grid_shape, g_k)`:
$$\kappa_{g_k}(x) \triangleq \text{L2Norm}\!\left(\text{Flatten}\!\left(\text{AdaptiveAvgPool2d}_{(g_k, g_k)}\big(\text{Reshape}_{H_f \times W_f}(\text{LayerNorm}_D(x))\big)\right)\right) \in \mathbb{R}^{B \times (g_k^2 D)}$$
where `LayerNorm_D` uses `eps=1e-5` (no affine parameters, matching `F.layer_norm(..., (D,))` in `losses.py:200`) and `L2Norm` uses `F.normalize(..., p=2, dim=-1, eps=1e-8)`.

### 1.3 Exact Definitions Across All Four Signal Paths

| Signal Path | Mathematical Definition | Shape & Dtype | Coordinate Space & Alignment Justification | Gradients / Frozen State |
|---|---|---|---|---|
| **1. Real-observation memory key** | $k_i = \kappa_{g_k}(E_\xi(o_i))$ | `float32 [g_k^2 * D]` | Canonical $\mathcal{S}$ projected by $\kappa_{g_k}$ | `torch.no_grad()`, `E_xi` frozen & `.eval()` |
| **2a. Real-observation query (`k = 0`)** | $q_t^{(0)} = \kappa_{g_k}(E_\xi(o_t))$ using causal observed `context_obs[:, -1]` | `float32 [B, g_k^2 * D]` | **Exact zero-gap match** (`cos(q_t^{(0)}(o), k(o)) = 1.0`) because `o_t` is causally observed at time `t` and encoded by the identical frozen `E_xi` | `torch.no_grad()`, `E_xi` frozen & `.eval()` |
| **2b. Predicted-state query (`k >= 1`)** | $q_{t+k}^{(k)} = \kappa_{g_k}(\hat{z}^{\text{mem}}_{t+k})$ | `float32 [B, g_k^2 * D]` | M2 trained `F_theta` (`L_pred = 0.0071`) specifically so $\text{LN}_D(\hat{z}_{t+k}) \approx \text{LN}_D(E_\xi(o_{t+k})) \in \mathcal{S}$; M3 continues optimizing $\hat{z}^{\text{mem}}_{t+k}$ against $\text{LN}_D(E_\xi(o_{t+k}))$ | Retrieval indices & `retrieved_indices` non-differentiable; query detached before top-`M` selection (`q_{t+k}.detach()`) |
| **3. Stored outcome delta** | $\Delta z_i = \text{Pool}_{(2,2)}\!\big(\text{LN}_D(E_\xi(o'_{i})) - \text{LN}_D(E_\xi(o_i))\big)$ | `float32 [4, D]` | Exact transition displacement in $\mathcal{S}$ | `torch.no_grad()`, `E_xi` frozen |
| **4. Memory-conditioned correction** | $\hat{z}^{\text{mem}}_{t+k+1} = \hat{z}^{\text{base}}_{t+k+1} + \tanh(\alpha_{\text{mem}}) \cdot g_{\text{conf}}(R.\text{max\_sim}) \cdot \text{Bridge}(\text{LN}_D(\hat{z}^{\text{base}}_{t+k+1}), R)$ | `float32 [B, N, D]` | `Bridge` cross-attends normalized $\tilde{z}^{\text{base}} \in \mathcal{S}$ (`Q`) over stored outcome deltas $\Delta z_m \in \mathcal{S}$ (`K, V`) and outputs a residual correction in $\hat{z}^{\text{base}}$ space (`z_hat_mem` normalized in `losses.py`) | Gradients flow strictly to `Bridge` (`alpha_mem`, `gate_proj`, `cross_attn`, `mlp`); `base_model` & `target_encoder` receive zero gradients (`grad=None`) |

**Why querying at `k = 0` with `E_xi(o_t)` is causally valid and strictly better than `z_t` (`P_rho(C_psi)`):**
At prediction step `t`, `o_t = context_obs[:, -1]` is already observed and stored in `AgentObservation.rgb`. Passing `o_t` through frozen `E_xi` leaks **zero** future frames (`o_{t+1..t+H}` are untouched) and eliminates M2's `C_psi/P_rho -> E_xi` projection gap completely at step `0`, guaranteeing exact identical-frame matching (`cos == 1.0`). At rollout steps `k >= 1`, `o_{t+k}` is unseen, so `q_{t+k}` must come from `z_hat_mem_{t+k}.detach()`.

### 1.4 Required Executable Alignment Tests (`tests/test_m3_alignment.py`)
1. **Identical-frame step-`0` identity (`k = 0`):** Given any batch of MiniGrid frames `o_t`, assert `torch.allclose(q_k0(o_t), store_key(o_t), atol=1e-6)` and cosine similarity `>= 0.999999`.
2. **Pretrained `k >= 1` rollout-vs-target coordinate alignment:** Using the frozen M2 checkpoint (`a320131` / `eval_results`) over held-out validation windows, measure mean `cos(kappa_{g_k}(z_hat_{t+k}), kappa_{g_k}(E_xi(o_{t+k})))` at `k = 1, 2, 3` against random cross-window cosine baseline `cos(kappa_{g_k}(z_hat_{t+k}), kappa_{g_k}(E_xi(o_other)))`. Assert true aligned cosine significantly exceeds negative cross-state cosine (`paired gap > 0`), quantifying any horizon drift at `k >= 1` before enabling multi-step re-querying (`M3.3` also benchmarks `k=0`-only retrieval vs `all-k` retrieval!).
3. **Zero-gradient isolation on queries & targets:** Assert after backward pass that `q_{t+k}` detachment leaves `target_encoder` params `requires_grad=False`, `grad is None`, and frozen `base_model` params with `grad is None`.

---

## 2. Empty-Memory and All-Invalid Attention Safety (CRITICAL)

Standard `torch.softmax` turns rows with all `-inf` logits into `NaN`, and `0.0 * NaN == NaN` propagates into both forward outputs and `.backward()` gradients. V3 mandates a NaN-proof safe path across all four edge cases.

### 2.1 Safe Masked Softmax Specification (`src/acwl/memory/ops.py`)
```python
def safe_masked_softmax(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute softmax strictly over ``valid_mask == True`` entries, returning exact zeros on all-False rows.

    Never places ``-inf`` into ``exp()`` or ``0/0`` into division, guaranteeing finite forward values
    and finite zero gradients on all-invalid rows across CPU and Apple MPS.
    """
    if valid_mask.dtype != torch.bool:
        raise TypeError(f"valid_mask must be bool, got {valid_mask.dtype}")
    has_valid = valid_mask.any(dim=dim, keepdim=True)
    # Replace invalid logits with a finite minimum of valid logits (or 0.0 if none valid) before exp.
    masked_for_max = torch.where(valid_mask, logits, torch.full_like(logits, -1e9))
    max_val = torch.where(has_valid, masked_for_max.max(dim=dim, keepdim=True).values, torch.zeros_like(logits[..., :1]))
    shifted = torch.where(valid_mask, logits - max_val.detach(), torch.zeros_like(logits))
    exp_vals = torch.exp(shifted) * valid_mask.to(dtype=logits.dtype)
    denom = exp_vals.sum(dim=dim, keepdim=True).clamp_min(eps)
    probs = exp_vals / denom
    return torch.where(has_valid, probs, torch.zeros_like(probs))
```
*Note on MPS safety:* Avoid `torch.float64` (`_accum_dtype(device)` uses `float32` on MPS) and avoid `-inf` / `nan` tensors anywhere in the graph.

### 2.2 Explicit Safe Handling Across All Four Edge Cases

| Edge Case | `MemoryRetriever` Output | `MemoryConditionedBridge` Behavior | Guaranteed Invariant |
|---|---|---|---|
| **1. Empty store (`len == 0`)** | Fast-path zero tensor allocation without indexing; `valid_mask = False`, `weights = 0.0`, `max_similarity = 0.0`, `retrieved_indices = -1` | `row_has_mem = valid_mask.any(dim=-1)` is all `False`; bridge skips/masks cross-attention output with exact `0.0` before residual addition | Output equals M2 `WorldModel` bit-for-bit (`max_abs_diff == 0.0`), all outputs & grads finite |
| **2. All candidates rejected by R3 eligibility mask (`~E_mask.any(dim=-1)`)** | Per-row mask selects zero candidates; invalid row receives `valid_mask[b, :] = False`, `weights[b, :] = 0.0`, `max_similarity[b] = 0.0` | Cross-attention runs `safe_masked_softmax` (all zeros for row `b`) and multiplies residual by `row_has_mem[b] == 0.0` | Zero `NaN`/`Inf` in row `b`; row `b` output matches unmodified M2 bit-for-bit even if other rows in the same batch hit memory! |
| **3. No candidates pass $\tau_{\text{sim}}$ (`sim_floor`)** | Same row-wise empty mask as Case 2: `valid_mask[b, :] = False`, `weights[b, :] = 0.0`, `max_similarity[b] = 0.0` | Same row-wise zero bypass; bridge gate receives `0.0` rather than uncalibrated negative similarities | Model degrades safely to M2 baseline on out-of-distribution states |
| **4. Zero-initialized gate (`alpha_mem == 0.0`) with active hits** | Populates valid Top-`M` `outcome_deltas`, `weights`, `max_similarity` normally | Computes `scale = torch.tanh(self.alpha_mem)` (`0.0`); `z_hat_mem = z_hat_base + scale * ...` | Output equals unmodified M2 `WorldModel` bit-for-bit (`max_abs_diff == 0.0`) with non-zero finite gradient flowing ONLY into `alpha_mem` (if hits exist) |

### 2.3 Required CPU & Apple MPS Safety Tests (`tests/test_m3_safety.py`)
Execute identically on **`device="cpu"`** and (when `torch.backends.mps.is_available()`) **`device="mps"`**:
1. Mixed batch test (`B = 4`: row `0` has valid hits, row `1` has all candidates below `sim_floor`, row `2` has all candidates rejected by `starting_state_id`, row `3` is valid): assert `torch.isfinite(out.pred_latents).all()`, `loss.backward()`, finite zero-NaN gradients on every trainable bridge parameter, AND rows `1, 2` match M2 `WorldModel` output with `max_abs_diff == 0.0`!
2. Empty store (`len == 0`) forward + backward test -> `max_abs_diff == 0.0` vs M2 `WorldModel` and finite zero gradients.
3. Active store + `alpha_mem == 0.0` forward + backward test -> `max_abs_diff == 0.0` vs M2 `WorldModel`, finite gradient on `alpha_mem`, `grad=None` on `base_model`.

---

## 3. Backbone Freezing and Memory Freshness (`Mode 1` Enforced in `M3 Phase A`)

### 3.1 `M3 Phase A` Strict Mode-1 Contract
For the entire `M3 Phase A` experiment suite (`M3.1–M3.4`), **`freeze_base_model = True` is mandatory and non-bypassable**:
- `MemoryAugmentedWorldModel.__init__(..., freeze_base_model: bool = True)` sets `requires_grad_(False)` and `.eval()` on `self.base_model` (`online_encoder`, `target_encoder`, `context_module`, `action_encoder`, `predictor`).
- `MemoryAugmentedWorldModel.train(mode=True)` leaves `self.base_model` in `.eval()` (so `GroupNorm`/attention/dropout state never shifts) while putting `self.bridge` in `.train(mode)`.
- `M3Trainer.train_step` asserts `base_model` checksums match initialization and `ema_update()` returns `0.0` without mutating `target_encoder`.
- **Freshness guarantee:** Because `E_xi` never moves after loading the M2 checkpoint and populating `EpisodicMemoryStore`, **zero encoder drift and zero stale-key mismatch occur in `M3 Phase A`**.

### 3.2 Deferred Mode-2 Requirements (Future Joint Fine-Tuning Only)
Mode 2 (`freeze_base_model = False`) is excluded from `M3 Phase A` and permitted only in a future follow-up experiment implementing all four safeguards:
1. Track `record.encoder_step: int` and `encoder_weight_hash: str` in `EpisodicMemoryStore`.
2. Invalidate / mark stale whenever `current_ema_step - record.encoder_step > max_staleness_steps` (e.g., `25` steps).
3. Run amortized background re-encoding in bounded chunks (`chunk_size <= 64` per step, preventing thrashing [`EpisodeReplayStore`'s `max_cached_frames=512`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/data/storage.py#L268) LRU cache) by fetching `(obs_frame_id, next_obs_frame_id)` from `EpisodeReplayStore.get_frame(...)`, recomputing `state_key`, `outcome_delta_compact`, `outcome_delta_key`, and resetting `encoder_step = current_ema_step`.
4. Evict any record whose underlying replay frame is unavailable, raising `RuntimeError` if stale ratio exceeds a configured cap (`e.g. > 5%`).

---

## 4. Corrected Memory Budget (`float32`, `C_ep = 4,096`, `D = 128`, `N_mem = 4`)

V2 omitted `outcome_delta_keys` in two summary estimates and mixed base-2 MiB (`1024^2`) with base-10 MB (`10^6`). Exact verified storage and runtime figures are below (`1 MiB = 1,048,576 B`; `1 MB = 1,000,000 B`):

### 4.1 Persistent `EpisodicMemoryStore` Memory (Exact Capacity `C_ep = 4,096`, `float32`)

| Component | Shape & Dtype per Entry | `g_k = 2` (`D_k = 512`) Bytes / MiB | `g_k = 4` (`D_k = 2,048`) Bytes / MiB |
|---|---|---|---|
| `state_keys` | `[C_ep, D_k]` `float32` (`4B`) | `8,388,608 B` (`8.00 MiB` / `8.39 MB`) | `33,554,432 B` (`32.00 MiB` / `33.55 MB`) |
| `outcome_deltas` (`N_mem=4, 2x2`) | `[C_ep, 4, 128]` `float32` (`4B`) | `8,388,608 B` (`8.00 MiB` / `8.39 MB`) | `8,388,608 B` (`8.00 MiB` / `8.39 MB`) |
| `outcome_delta_keys` (dedup norm) | `[C_ep, 512]` `float32` (`4B`) | `8,388,608 B` (`8.00 MiB` / `8.39 MB`) | `8,388,608 B` (`8.00 MiB` / `8.39 MB`) |
| Numeric arrays (`actions`, `repeats`, `rewards`, `term/trunc`, `error/surprise/salience`, `step_ids`, `hit_count`, `last_used`, `encoder_step`) | `66 B / entry` | `270,336 B` (`0.26 MiB` / `0.27 MB`) | `270,336 B` (`0.26 MiB` / `0.27 MB`) |
| Python/str provenance (`env_id`, `split_tag`, `episode_key`, `starting_state_id`, frame IDs) | `~450 B / entry` (est. CPython overhead) | `~1,843,200 B` (`~1.76 MiB` / `~1.84 MB`) | `~1,843,200 B` (`~1.76 MiB` / `~1.84 MB`) |
| **Total Persistent Store RAM** | — | **`~26.02 MiB` (`27.28 MB`)** *(tensors: `24.26 MiB`)* | **`~50.02 MiB` (`52.45 MB`)** *(tensors: `48.26 MiB`)* |

*(Note: Keeping `outcome_delta_keys` strictly on CPU while placing lookup `state_keys` and `outcome_deltas` on MPS reduces MPS device allocation by `8.00 MiB` -> `16.00 MiB` (`g_k=2`) or `40.00 MiB` (`g_k=4`) on device.)*

### 4.2 Peak Temporary Runtime Memory per Step (`B = 32`, `H = 4`, `M = 4`, `N = 100`, `4` Attn Heads)

Rollout retrieval executes sequentially per step `k = 0..H-1` (only `RetrievedMemoryBatch` outputs across `k` are retained if needed for backward):

| Runtime Tensor Group | Shapes & Dtypes (`B = 32`) | Temporary Peak (`g_k = 2` / `g_k = 4`) |
|---|---|---|
| Query `q_{t+k}` + `u_k` | `[32, D_k]` + `[32, 128]` `float32` | `0.08 MiB` / `0.27 MiB` |
| Eligibility mask `E_mask` | `[32, 4096]` `bool` (`1B`) | `0.125 MiB` (`128 KiB`) |
| Similarity & score matrices (`s_state`, `s_act`, `score`, `valid_logits`) | `4 x [32, 4096]` `float32` | `2.00 MiB` |
| `RetrievedMemoryBatch` (retained for `k = 0..H-1`) | `4 x ([32, 4, 4, 128] + [32, 4] + ...)` `float32` | `~1.02 MiB` (`0.255 MiB` per step `k`) |
| `MemoryConditionedBridge` Cross-Attn + MLP activations & grads (`H = 4` steps) | `Q [32, 100, 128]`, `KV [32, 16, 128]`, `attn [32, 4, 100, 16]`, MLP `[32, 100, 128]` | `~5.0–7.5 MiB` (incl. autograd saved tensors across `H=4`) |
| **Total Peak Temporary Runtime Memory** | — | **`~8.2–11.0 MiB`** *(constant across `g_k=2/4` within `0.2 MiB`)* |

**Combined Footprint (`Persistent + Peak Runtime`):** **`~34–37 MiB`** (`g_k=2`) or **`~58–61 MiB`** (`g_k=4`) — trivially fits on 16 GiB CPU/MPS alongside `WorldModel` (`~4.3 MiB` weights).

---

## 5. `action_mismatch_retrieval` Control Specification

### 5.1 Exact Evaluation Protocol
Evaluated strictly at `.eval()` / `torch.no_grad()` on a trained `MemoryAugmentedWorldModel` (`episodic_surprise_prioritized`):
1. **`F_theta` receives the TRUE action `a_b`:** `z_hat_base = base_model.predictor.step(z_hat, action_encoder(a_b))` is computed normally with the true candidate/ground-truth action.
2. **`MemoryRetriever` queries with a deterministic WRONG action $a'_b \ne a_b$:**
   $$a'_b = (a_b + \Delta_b) \bmod n, \qquad \Delta_b \sim \text{Uniform}\{1, \dots, n - 1\} \text{ (seeded by `eval_seed`)}$$
3. **All non-action invariants remain preserved inside `MemoryRetriever.query_step`:**
   - Exact `env_id == mem.env_id`
   - Exact `action_repeat == mem.action_repeat`
   - Exact state similarity threshold $s^{\text{state}}_{b, i} \ge \tau_{\text{sim}}$ (on true query $q_{t+k}$)
   - Identical `split_tag`, `anchor_step_t`, `starting_state_id`, and transition-clone masks.
4. **Matched-Validity Diagnostic Slice (`both_valid`):**
   Because wrong action $a'_b$ might fail `sim_floor` slightly more/fewer times than $a_b$, report metrics on **both**:
   - Full evaluation set (including gate hit rates `hit_rate(a_b)` vs `hit_rate(a'_b)`), AND
   - Strictly paired `both_valid` subset `{b : has_valid(a_b) and has_valid(a'_b)}` (guaranteeing identical query counts and active gating).

### 5.2 Scientific Validity & Interpretation
- **Why valid:** Holding `F_theta`'s parametric action input fixed at true `a_b` while swapping *only* the retrieved action key from `a_b` to `a'_b` tests whether retrieved memory deltas encode `(state, action) -> outcome` semantics rather than state-only scene priors (or smoothing heuristics).
- **Interpretation rules:**
  - **If `action_mismatch_retrieval` is significantly worse than `episodic_surprise_prioritized` (and drops toward or below `zeroed_memory_bridge`):** Confirms the bridge actively relies on action-specific retrieved outcomes.
  - **If `action_mismatch_retrieval` performs similarly to (or better than) `episodic_surprise_prioritized` on `both_valid`:** Falsifies action-specific memory use, proving the bridge only extracts state-invariant cues or acts as a generic smoothing adapter.

---

## 6. Final `M3.1–M3.4` Implementation Readiness Matrix

Scope strictly covers **Minimal Episodic Memory (`Phase A`)**. Conditional `Phase B` (`WorkingMemoryBuffer`) remains out of scope until `M3.4` results are evaluated.

| Milestone & Modules | Exact Interface & Tensor Shapes | Gradient & Freeze Behavior | Persistence Behavior | Unit Tests & Acceptance Criteria |
|---|---|---|---|---|
| **M3.1 — Spatial Keys, Surprise & Episodic Store**<br>`src/acwl/memory/{ops,keys,surprise,episodic,retriever}.py` | - `safe_masked_softmax(logits, mask)`<br>- `project_spatial_key(tokens [B,N,D], grid_shape, g_k) -> [B, g_k^2*D]` (`float32`)<br>- `SurpriseScorer.score(pred [B,N,D], target_next [B,N,D], target_cur [B,N,D])`<br>- `EpisodicMemoryStore(capacity=4096, key_grid_size=2, env_id=...)`<br>- `MemoryRetriever.query_step(...) -> RetrievedMemoryBatch` | Strictly non-differentiable `torch.no_grad()` store & `safe_masked_softmax`; query `q_{t+k}` detached before retrieval | Atomic save/load (`temp + fsync + os.replace`) of `episodic_store.pt` storing `float32` tensors + JSON/dict provenance metadata; `overwrite=False` safety | - `test_m3_safety.py`: CPU + MPS `safe_masked_softmax` finite/zero-grad on all-`False` & empty stores.<br>- `test_m3_memory_store.py`: `g_k=2/4` door-vs-wall separation, outcome-aware dedup preserving `(door_open vs no_change)`, diversity+priority eviction at `C_ep`, save/load parity.<br>- `test_m3_leakage.py`: `0` sibling `starting_state_id`, future `step_id >= anchor_step_t`, clone, or `val/test` split leaks. |
| **M3.2 — Bridge & Wrapper Model**<br>`src/acwl/models/{memory_bridge,memory_world_model}.py` | - `MemoryConditionedBridge(latent_dim=128, num_heads=4, key_grid_size=2, val_grid_size=2)`<br>- `MemoryAugmentedWorldModel(base_model: WorldModel, bridge: ..., retriever: ..., freeze_base_model: bool = True)`<br>- `forward(context_obs_hwc [B,K,H,W,3], rollout_actions [B,H], ..., action_repeats [B,H], episode_keys, anchor_steps, starting_state_ids, eval_mode="normal") -> MemoryWorldModelOutput` | **Mode 1 (`freeze_base_model=True`) enforced:** `base_model` & `target_encoder` `.eval()`, `requires_grad=False`, `grad=None`; `bridge` trainable (`alpha_mem=0` init); `ema_update` returns `0.0` | `load_m2_backbone(ckpt_path, m3_model)` loads into `m3_model.base_model`; `save_checkpoint` / `load_checkpoint` operate on full `m3_model` cleanly | - `test_m3_alignment.py`: `k=0` `q(o_t) == k(o_t)` (`cos >= 0.999999`), `k >= 1` alignment check vs random baseline.<br>- `test_m3_bridge_parity.py`: CPU + MPS `max_abs_diff == 0.0` vs M2 `WorldModel` at `alpha_mem=0`, empty memory, and all-invalid rows; exact `checkpoint` reload parity (`max_abs_diff == 0.0`); frozen `base_model` & `target_encoder` `grad=None`. |
| **M3.3 — Dataset, Calibration & `M3Trainer`**<br>`src/acwl/training/{m3_dataset,m3_trainer}.py`, `src/acwl/config.py` (`M3Config` only when coding begins) | - `M3SequenceBatch` (full §3.1 contract)<br>- `M3ReplaySampler` (canonical sorted `EpisodeKey` chains + counterfactual index linkage)<br>- `M3Trainer` (`train_step`, `evaluate(mode in {"normal","zeroed_bridge","retrieval_shuffled","action_mismatch"})`, `calibrate_sim_floor_on_val(...)`) | Reuses M2 [`masked_huber_prediction_loss`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/losses.py#L134-L241) + `check_finite_loss_and_grads`; `.eval()` checks 0 state/param/buffer/store mutation | Writes `metrics.jsonl`, `checkpoints/step_*.pt`, `memory/episodic_store.pt`, and calibration metadata | - `test_m3_trainer.py`: `M3Trainer` step updates only `bridge`, `.eval()` immutability across all 4 eval modes, `retrieval_shuffled` permutes `(deltas, weights, valid_mask, max_sim, surprise)` jointly, `action_mismatch` preserves `env_id`/`action_repeat`/`sim_floor` while altering only query action `a'_b`, validation-only `sim_floor` calibration isolated from test split. |
| **M3.4 — Controlled MiniGrid Multi-Seed Ablation Runner**<br>Experiment runner + `M3_PHASE_A_EVALUATION.md` | Runs all 7 conditions (`no_memory`, `zeroed_memory_bridge`, `episodic_uniform_no_surprise`, `episodic_surprise_prioritized`, `retrieval_shuffled_control`, `action_mismatch_retrieval`, `m2_long_context_K16`) on `80/20` counterfactual + `60`-ep splits across seeds `[42, 43, 44]` | All conditions frozen-backbone Mode 1 (`no_memory` uses M2 directly, bridge ablations share identical capacity) | Saves per-seed JSONs, checkpoints, and store artifacts cleanly | - **Gate:** All unit/safety/leakage/alignment tests pass (`-W error` on CPU & MPS); report honest `mean +/- std` results for `val_loss`, `static_toggle_h1`, `distinct_outcome_top1`, `both_valid` `action_mismatch`, and `delta_from_zeroed_bridge`. |

---

## Remaining Unresolved Technical Decisions (Locked Until `M3.3` Validation Run)

1. **`memory_key_grid_size` ($g_k = 2$ vs. $g_k = 4$):** Both are supported via configuration and benchmarked strictly on the **validation** split in `M3.3` (measuring `static_toggle_h1` / counterfactual retrieval F1 vs runtime latency) before running final held-out evaluation.
2. **Calibrated $\tau_{\text{sim}}$ (`sim_floor`) & Outcome Deduplication ($\tau_{\text{outcome\_dedup}}$):** Set deterministically per environment/backbone via validation-only negative-pair quantiles (`M3.3`) rather than hardcoded constants.
3. **`k = 0`-only vs. `all-k` Multi-Step Retrieval (`k >= 1`):** Quantify step-`1..3` query-key alignment gap in `tests/test_m3_alignment.py`; if predicted-state queries `q_{t+k}` (`k >= 1`) degrade precision due to horizon drift, `M3.4` will include a clean `k=0`-only retrieval flag comparison.
