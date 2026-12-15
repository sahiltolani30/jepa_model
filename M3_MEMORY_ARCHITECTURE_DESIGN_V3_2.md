# ACWL M3 — Memory Architecture Design V3.2 (Targeted Audit Corrections)

**Status:** Audited Final Technical Specification (Ready for `M3.1` Implementation)  
**Branch:** `feat/m2-core-world-model`  
**Frozen M2 Baseline Commit:** `a320131ded760e7e8acb00c64143fc334bb8e192`  
**Amends & Freezes Targeted Specifications In:** [M3_MEMORY_ARCHITECTURE_DESIGN_V3_1.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_MEMORY_ARCHITECTURE_DESIGN_V3_1.md)  

---

## Scope & Relationship to V3.1

This V3.2 specification resolves the six remaining implementation ambiguities (R1–R6) identified during the targeted audit of [M3_MEMORY_ARCHITECTURE_DESIGN_V3_1.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_MEMORY_ARCHITECTURE_DESIGN_V3_1.md), while **preserving** V3.1's architecture, `k0_only` Phase A lock, `freeze_base_model=True` Mode-1 invariant, `safe_masked_softmax` formulation, and all V3.1 §4 acceptance criteria. Where V3.2 amends a constructor field, scoring rule, device rule, index convention, test case, or online-memory rule in V3.1, V3.2 is authoritative.

---

## R1 — Frozen Retrieval Scoring Specification (Amends V3.1 §1.5 & V2 §5.2)

### R1.1 Scoring Parameters & Validation Rules
`MemoryRetriever.__init__(...)` enforces finite non-boolean numeric validation on every scoring hyperparameter:
- `top_m: int = 4` (`>= 1`)
- `sim_floor: float = 0.0` (finite, `[-1.0, 1.0]`)
- `temperature: float = 0.1` (finite, strictly `> 0.0`)
- `w_state: float = 1.0` (finite, `>= 0.0`)
- `w_act: float = 0.25` (finite, `>= 0.0`)
- `w_surp: float = 0.10` (finite, `>= 0.0`)
- `w_rec: float = 0.05` (finite, `>= 0.0`)
- `lambda_exact: float = 0.7` (finite, `[0.0, 1.0]`)
- `require_exact_action: bool = True`
- `retrieval_scope: Literal["k0_only"] = "k0_only"`

### R1.2 Complete Mathematical Equation (`k_step == 0`, Store Length `L >= 1`)
For batch item `b in [0, B)`, stored memory slot `i in [0, L)`:

1. **Effective query action (supporting `action_mismatch_retrieval`):**
   - `eff_action[b] = override_action_tokens[b]` if `override_action_tokens is not None` else `action_tokens[b]`.
   - `eff_action_embed[b] = override_action_embeds[b]` if `override_action_embeds is not None` else `action_embeds[b]`.

2. **Structural eligibility mask $E^{\text{struct}}_{b, i} \in \{\text{True}, \text{False}\}$:**
   Slot `i` is structurally eligible for item `b` iff **all** hold:
   - Split rule (frozen in **R6** below; training/val/test require `mem.split_tag == "train"`).
   - Environment & repeat match: `mem.env_id == query_meta.env_ids[b]` and `mem.action_repeat == action_repeats[b]`.
   - Anchor-locked causal boundary (**R4**): `not (mem.episode_key == query_meta.episode_keys[b] and mem.step_id >= query_meta.anchor_steps[b])`.
   - Sibling barrier: `query_meta.starting_state_ids[b] is None or mem.starting_state_id != query_meta.starting_state_ids[b]`.
   - Exact transition clone barrier (only when `query_meta.exclude_exact_clones is True`): `not (mem.obs_frame_id == query_meta.query_frame_ids[b] and mem.action_token == eff_action[b] and mem.next_obs_frame_id == query_meta.target_frame_ids[b])`.
   - Exact action filter (when `require_exact_action is True`): `mem.action_token == eff_action[b]`.

3. **State similarity $s^{\text{state}}_{b, i} \in [-1.0, 1.0]$:**
   Normalize queries defensively with `F.normalize(query_keys.detach(), p=2, dim=-1, eps=1e-8)` (`state_keys[:L]` are already unit L2-normalized `float32`), compute inner product, and clamp strictly for float32 rounding:
   $$s^{\text{state}}_{b, i} = \operatorname{clamp}\!\big(\hat{q}_b^\top \hat{K}_{\text{mem}, i},\; -1.0,\; 1.0\big)$$

4. **Thresholded eligibility mask $\tilde{E}_{b, i} \in \{\text{True}, \text{False}\}$:**
   $$\tilde{E}_{b, i} = E^{\text{struct}}_{b, i} \land \big(s^{\text{state}}_{b, i} \ge \text{sim\_floor}\big)$$

5. **Action similarity $s^{\text{act}}_{b, i} \in [-1.0, 1.0]$:**
   Let $m^{\text{rep}}_{b, i} = \mathbb{I}[\text{mem.action\_repeat}_i == r_b]$ and $m^{\text{exact}}_{b, i} = \mathbb{I}[\text{mem.action\_token}_i == \text{eff\_action}_b]$.
   - If `lambda_exact < 1.0` AND `eff_action_embed is not None` AND `action_embeds_table is not None`:
     $$c^{\text{act}}_{b, i} = \langle \operatorname{L2Norm}(A_{\text{table}}[\text{mem.action\_token}_i]),\; \operatorname{L2Norm}(\text{eff\_action\_embed}_b) \rangle \in [-1.0, 1.0]$$
     *(computed via `F.normalize(..., p=2, dim=-1, eps=1e-8)`, yielding exact `0.0` if an embedding vector has norm `<= 1e-8`).*
   - Otherwise (including `lambda_exact == 1.0` or when `eff_action_embed is None` or `action_embeds_table is None`):
     $$c^{\text{act}}_{b, i} = m^{\text{exact}}_{b, i}$$
   - Combined action relevance:
     $$s^{\text{act}}_{b, i} = m^{\text{rep}}_{b, i} \cdot \Big(\lambda_{\text{exact}} \, m^{\text{exact}}_{b, i} + (1.0 - \lambda_{\text{exact}}) \, c^{\text{act}}_{b, i}\Big)$$
   *(Note: Under default `require_exact_action=True`, all eligible candidates have `m^exact == 1.0`, so `s_act == 1.0` whenever `action_embeds` match or are omitted; under `require_exact_action=False`, `lambda_exact` interpolates continuously between discrete token identity and learned `ActionEncoder` cosine similarity.)*

6. **Surprise contribution:**
   $$g^{\text{surp}}_i = \tanh\!\big(\operatorname{clamp}(\text{mem.surprise}_i,\; -10.0,\; 10.0)\big) \in (-1.0, 1.0)$$
   weighted by `+ w_surp * g^surp_i` (`0.0` when `w_surp == 0.0`).

7. **Recency contribution (`age_norm`):**
   Using the monotonic persistent store clock `C_clk = store.logical_clock` (`>= max_{j < L} last_used_step_j`, never mutated during `.eval()`):
   $$\text{raw\_age}_i = \max(0,\; C_{\text{clk}} - \text{mem.last\_used\_step}_i), \qquad \text{age\_norm}_i = \frac{\text{raw\_age}_i}{\max(1,\; \max_{0 \le j < L} \text{raw\_age}_j)} \in [0.0, 1.0]$$
   weighted by `- w_rec * age_norm_i` (most recently used / inserted entries incur zero penalty).

8. **Combined candidate score:**
   For all `(b, i)`:
   $$\text{score}_{b, i} = w_{\text{state}} \, s^{\text{state}}_{b, i} + w_{\text{act}} \, s^{\text{act}}_{b, i} + w_{\text{surp}} \, g^{\text{surp}}_i - w_{\text{rec}} \, \text{age\_norm}_i$$

### R1.3 Top-`M` Selection, Deterministic Tie-Breaking, Temperature Normalization & Empty Fallback
Let $M = \text{self.top\_m}$ and $K = \min(M, L)$:

1. **Strict Partition Above Invalid Entries:** Compute `min_valid = score[tilde_E].min() - 1.0` if `tilde_E.any()` else `0.0`. Set `masked_scores = torch.where(tilde_E, score, torch.full_like(score, min_valid))`, ensuring invalid entries ALWAYS rank strictly below every valid score (even negative scores).
2. **Deterministic Tie-Breaking (Order-Reproducible Across CPU & MPS):**
   Among candidates in row `b`, rank descending by **`(score_{b, i} DESC, memory_idx ASC)`** (i.e., exact float32 score equality always selects smaller `memory_idx` first, never hardware-dependent `topk` tie order).
   - Take the first $K$ columns `sel_idx [B, K]` and `sel_valid = tilde_E.gather(1, sel_idx)` (`[B, K]`).
   - If $K < M$, right-pad `sel_idx` with `-1`, `sel_valid` with `False`, and `sel_scores` with `0.0` to width `M`.
   - Set `retrieved_indices[b, m] = sel_idx[b, m]` where `sel_valid[b, m]` else `-1`.
3. **Temperature & Weight Normalization:**
   $$\text{logits}_{b, m} = \frac{\text{sel\_scores}_{b, m}}{\text{temperature}}$$
   $$\alpha_{b, \cdot} = \text{safe\_masked\_softmax}(\text{logits}_{b, \cdot},\; \text{sel\_valid}_{b, \cdot},\; \text{dim}=-1)$$
   So valid weights are non-negative and sum to `1.0` (`atol=1e-5`), invalid slots are exact `0.0`, and rows with no valid slot receive exact `0.0` everywhere.
4. **Scalar Aggregations:**
   - `max_similarity[b]`: $\max_{m : \text{sel\_valid}_{b, m}} s^{\text{state}}_{b, \text{sel\_idx}_{b, m}}$, or exact `0.0` if `~sel_valid[b].any()`.
   - `mean_surprise[b]`: $\sum_{m=0}^{M-1} \alpha_{b, m} \cdot \text{surprise}_{\text{sel\_idx}_{b, m}}$, yielding weighted surprise on valid rows and exact `0.0` if `~sel_valid[b].any()`.
5. **No-Eligible-Memory Fallback:** If `L == 0` or `not tilde_E[b].any()`, row `b` produces exact `valid_mask[b] = False`, `weights[b] = 0.0`, `outcome_deltas[b] = 0.0`, `max_similarity[b] = 0.0`, `mean_surprise[b] = 0.0`, `retrieved_indices[b] = -1`.

---

## R2 — Frozen Admission, Deduplication, Priority & Eviction Algorithms (Amends V3.1 §1.3)

All `EpisodicMemoryStore.__init__` parameters (`capacity >= 1`, `tau_dedup in [-1, 1]`, `tau_outcome_dedup in [-1, 1]`, `tau_insert` finite, `diversity_fraction in [0.0, 1.0)`, `eviction_weights = (w_s, w_u, w_rew, w_lru)` all finite `>= 0.0`) are validated on construction. Store maintains monotonic integer `logical_clock: int` (initialized `0`, persisted in `save()`/`load()`).

Execution order inside `EpisodicMemoryStore.add(..., current_step=0, force_insert=False)`:

### Step 1 — Duplicate `(episode_key, step_id)` Reject
Check `_seen_transitions`: if `(episode_key, step_id)` is already in store, raise `ValueError`. Validate `current_step` is a non-bool integer `>= 0`. Compute tentative clock `C_clk = max(self.logical_clock, current_step)`.

### Step 2 — Candidate Group & Duplicate Merging
Let same-spec index set be:
$$\mathcal{C} = \big\{i \in [0, L) : (\text{env\_id}_i, \text{split\_tag}_i, \text{action\_token}_i, \text{action\_repeat}_i) == (\text{env\_id}, \text{split\_tag}, \text{action\_token}, \text{action\_repeat})\big\}$$
On CPU (`float32`), compute for every $i \in \mathcal{C}$:
- $s^{\text{state}}_i = \operatorname{clamp}(\text{state\_key}^\top \text{state\_keys}_i,\; -1.0,\; 1.0)$
- $s^{\text{outcome}}_i = \text{outcome\_sim}(\text{new\_delta\_key},\; \text{outcome\_delta\_keys}_i)$ (zero-delta static rule from V3.1 §1.3)

Find mergeable candidates $\mathcal{M} = \{i \in \mathcal{C} : s^{\text{state}}_i \ge \tau_{\text{dedup}} \land s^{\text{outcome}}_i \ge \tau_{\text{outcome\_dedup}}\}$.
- **If $\mathcal{M} \ne \emptyset$:** Pick $i^* = \arg\max_{i \in \mathcal{M}} (s^{\text{state}}_i + s^{\text{outcome}}_i,\; -i)$ (largest combined similarity; tie-break by smallest `memory_idx`). Perform **in-place metadata merge** (leaving `state_keys[i*]`, `outcome_deltas[i*]`, and original transition provenance intact so stored keys never drift from `obs_frame_id`):
  - `hit_count[i*] += 1`
  - `last_used_step[i*] = max(last_used_step[i*], current_step)`
  - `surprise[i*] = max(surprise[i*], float(surprise))`
  - `pred_error[i*] = 0.5 * pred_error[i*] + 0.5 * float(pred_error)`
  - `salience[i*] = max(salience[i*], float(salience))`
  - `self.logical_clock = C_clk`
  - Return `"merged"`.

### Step 3 — Admission Gate (Non-Merged Record)
Let `cur_size = L` and `has_conflicting_outcome = any(s_state_i >= tau_dedup and s_outcome_i < tau_outcome_dedup for i in C)`.
- **Admit (`admit = True`)** iff **at least one** condition holds:
  1. `force_insert is True`
  2. `cur_size < 0.5 * self.capacity` (store below 50% capacity)
  3. `surprise >= self.tau_insert`
  4. `reward != 0.0` or `terminated is True` or `truncated is True`
  5. `has_conflicting_outcome is True` (protects diverging outcomes at identical states, e.g., `door_toggled` vs `no_change`, from being filtered by `tau_insert`)
  6. `C == empty` or `max(s_state_i for i in C) < self.tau_dedup`? **Clarification:** If condition 6 accepted *all* states `< tau_dedup` unconditionally above `0.5 * capacity`, `tau_insert` would rarely apply. Therefore condition 6 is **strictly NOT an unconditional bypass**: novel state-action regions where `max(s_state_i for i in C) < tau_dedup` still require `surprise >= tau_insert` once `cur_size >= 0.5 * capacity`, **unless `C` is completely empty** (always admit the first observation of a new `(env, action, repeat)` key!).
- If `not admit`: leave store buffers and `logical_clock` unchanged, and return `"skipped_low_priority"`.

### Step 4 — Priority Calculation (`eviction_weights = (w_s, w_u, w_rew, w_lru)`)
For any record `r` (`hit_count_r`, `last_used_step_r`, `surprise_r`, `reward_r`, `terminated_r`) evaluated under `C_clk`:
$$\text{raw\_age}_r = \max(0,\; C_{\text{clk}} - \text{last\_used\_step}_r), \qquad \text{max\_age} = \max\!\Big(1,\; \max_{0 \le j < L} \text{raw\_age}_j,\; \max(0, C_{\text{clk}} - \text{current\_step})\Big)$$
$$\text{age\_norm}_r = \frac{\text{raw\_age}_r}{\text{max\_age}} \in [0.0, 1.0], \qquad \mathbb{I}_{\text{rew}, r} = \mathbb{I}\!\big[|\text{reward}_r| > 0.0 \;\lor\; \text{terminated}_r\big]$$
$$\operatorname{prio}(r) = w_s \cdot \text{surprise}_r + w_u \cdot \ln(1 + \text{hit\_count}_r) + w_{\text{rew}} \cdot \mathbb{I}_{\text{rew}, r} - w_{\text{lru}} \cdot \text{age\_norm}_r$$
*(For the incoming record `r_in`: `hit_count = 0`, `last_used_step = current_step`.)*

### Step 5 — Capacity Handling, Diversity Reservation & Victim Eviction
- **If `cur_size < self.capacity`:** Write incoming record at `slot = cur_size`, set `memory_idx = slot`, increment `size += 1`, update `_seen_transitions`, set `self.logical_clock = C_clk`, and return `"inserted"`.
- **If `cur_size == self.capacity`:**
  1. **Diversity reservation count:**
     $$N_{\text{div}} = \min\!\big(\lfloor \text{diversity\_fraction} \cdot \text{capacity} \rfloor,\; \text{capacity} - 1\big)$$
     *(Guarantees `capacity - N_div >= 1` evictable slots whenever `capacity >= 1`.)*
  2. **Within-group redundancy score per slot $i \in [0, L)$:**
     Let $\mathcal{G}_i = \{j \in [0, L) \setminus \{i\} : (\text{env\_id}_j, \text{split\_tag}_j, \text{action\_token}_j, \text{action\_repeat}_j) == (\text{env\_id}_i, \text{split\_tag}_i, \text{action\_token}_i, \text{action\_repeat}_i)\}$:
     $$\text{redundancy}_i = \begin{cases} \max_{j \in \mathcal{G}_i} \big(\text{state\_keys}_i^\top \text{state\_keys}_j\big) & \text{if } \mathcal{G}_i \ne \emptyset \\ -1.0 & \text{if } \mathcal{G}_i = \emptyset \end{cases}$$
     Rank all $L$ slots by ascending key `(redundancy_i, -prio(i), i)` (lowest redundancy = most unique experience protected first; ties favor keeping higher priority, then lower `memory_idx`). Mark the first $N_{\text{div}}$ slots as `protected`.
  3. **Evictable victim selection:**
     Let $\mathcal{P}_{\text{evict}} = [0, L) \setminus \text{protected}$ (`len >= 1`). Pick:
     $$i_{\text{victim}} = \arg\min_{i \in \mathcal{P}_{\text{evict}}} \big(\operatorname{prio}(i),\; \text{last\_used\_step}_i,\; \text{step\_id}_i,\; i\big)$$
     *(Lowest priority first; ties evict oldest `last_used_step`, then earlier `step_id`, then smaller `memory_idx`.)*
  4. **Incoming comparison & decision:**
     - Compute $\operatorname{prio}(r_{\text{in}})$.
     - If `(not force_insert) and prio(r_in) <= prio(i_victim)`: **reject incoming record**, leave store buffers and `logical_clock` unmodified, and return `"skipped_low_priority"`.
     - Otherwise: remove `(episode_key[i_victim], step_id[i_victim])` from `_seen_transitions`, overwrite slot `i_victim` in place (`memory_idx = i_victim`), register `(episode_key, step_id) -> i_victim`, set `self.logical_clock = C_clk`, and return `"inserted"`.

---

## R3 — Reconciled CPU / MPS Storage & Tensor Device Contracts (Amends V3.1 §1.1, §1.3, §1.4, §1.5)

No contradictions remain across the four lifecycle stages:

| Lifecycle Stage | `state_key(s)` Device | `outcome_delta(s)` Device | `outcome_delta_key(s)` Device | Metadata / Numeric Buffers Device | Reconciled Rule |
|---|---|---|---|---|---|
| **1. Materialized `EpisodicMemoryRecord`** (`get_record(idx, *, device="cpu")`) | Same `record_device` (default `cpu`) | Same `record_device` (default `cpu`) | Same `record_device` (default `cpu`) | Python scalars | Every single `EpisodicMemoryRecord` requires all 3 tensors to reside on the **same device** (`cpu` default). Calling `get_record(idx, device=...)` transfers `outcome_delta_key` cleanly to match `device`. |
| **2. Persistent `EpisodicMemoryStore` in RAM** | `store.device` (`cpu` or `mps`) | `store.device` (`cpu` or `mps`) | **`torch.device("cpu")` always** | Numeric filter buffers (`action_tokens`, `action_repeats`, `surprise`, `last_used_step`) mirrored on `store.device` for fast vectorized masking; full arrays + provenance on CPU | Preserves V3's `8.00 MiB` MPS RAM optimization cleanly because `outcome_delta_keys` is read **only** during CPU `add()` deduplication and is never accessed in `query_step()`. `store.add()` computes & stores `outcome_delta_key` on CPU inside `no_grad`. |
| **3. Temporary `query_step` & `RetrievedMemoryBatch`** | `query_device = query_keys.device` (`cpu` or `mps`) | All 6 `RetrievedMemoryBatch` tensors on `query_device` | Never accessed | Similarity, mask, softmax, & tie-break gather run in `torch.float32` on `query_device` | If `query_device != store.device`, `MemoryRetriever` raises a clear `ValueError` unless auto-projection is requested; standard contract requires `store.device == world_model.device == query_device` (or `.to(device)` at setup). Zero `torch.float64` operations on `mps`. |
| **4. Serialization (`save` / `load`)** | Saved on `cpu`; loaded to `map_location` | Saved on `cpu`; loaded to `map_location` | **Saved on `cpu`; loaded on `cpu` always** | Saved on CPU; filter mirrors loaded to `map_location` | `save()` snapshots to CPU so checkpoints are hardware-portable between MPS Macs and CPU hosts; `load(path, map_location=...)` places hot retrieval tensors on `map_location` and keeps `outcome_delta_keys` on CPU. |

---

## R4 — Exact Anchor-Step, Query-Frame & Target-Frame Semantics (Amends V3.1 §1.5, §1.7, §2.1 & §4)

### R4.1 Formal Definitions & Index Conversion
Consistent directly with M2 [`ReplaySequenceSampler._build_batch`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/dataset.py#L213-L246) and [`collect_minigrid_counterfactual_dataset`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/data/counterfactual.py#L1121-L1125):

- **`step_ids` (`int64 [B, H]`):** `step_ids[b, k]` is the **pre-action transition step index** in `episode_keys[b]` identifying transition `(o_{t+k}, a_{t+k}) -> o_{t+k+1}` (`TransitionRecord.step_id`), or `-1` where `valid_mask[b, k]` is `False`.
- **`step_ids[:, 0]` semantics:** Explicitly identifies the **action transition `(o_t, a_t) -> o_{t+1}` beginning at anchor observation `o_t` (`context_obs[:, -1]`)**, **NOT** the resulting post-action observation `o_{t+1}` (`AgentObservation.step_id == t + 1`).
- **`anchor_steps` (`int64 [B]`):** Equals `step_ids[:, 0] = t` (`>= 0`), held fixed at `t` across all rollout steps `k = 0 .. H-1` (even in future deferred `k >= 1` experiments, causal cutoff never advances from `t` to `t + k`).
- **`query_frame_ids` (`tuple[str, ...]`, `len = B`):** SHA-256 frame ID of causal anchor frame `o_t = context_obs[:, -1]` (`context_obs_frame_ids[b][-1]`).
- **`target_frame_ids` (`tuple[str, ...] | None`):** SHA-256 frame ID of step-0 future frame `o_{t+1} = target_obs[:, 0]` (`target_obs_frame_ids[b][0]`). Must be **`None`** whenever `for_training=False` (`eval`/`test`/`val`/`online`); during `for_training=True` (`split_tag="train"`), used strictly as an opaque string equality operand for exact cross-trajectory transition-clone masking.

**Exact Index Conversion Identities:**
- For any valid rollout step $k \in [0, H)$ (`transition_step_id = step_ids[b, k]`):
  - Pre-action observation index = `transition_step_id` (`o_{t+k}`)
  - Post-action target observation `AgentObservation.step_id` = `transition_step_id + 1` (`o_{t+k+1}`)
- For live online stepping where `obs_t` has `AgentObservation.step_id == s_obs`:
  - Anchor transition index is `anchor_step = s_obs` (the upcoming transition `(obs_t, a_t) -> obs_{t+1}`).
  - The most recent completed transition already inserted into online memory has `mem.step_id == s_obs - 1 < anchor_step` (ending at outcome observation `s_obs == obs_t`).
- **Causal boundary proof (`mem.episode_key == cur_ep`):** Blocking `mem.step_id >= anchor_steps[b]` rejects `mem.step_id == t` (the exact transition `(o_t, a_t) -> o_{t+1}`) and all future transitions `> t`, permitting only transitions `<= t - 1` whose outcome frames (`<= o_t`) were strictly causally observed on or before `o_t`.

### R4.2 Mandatory Adversarial Same-Episode Boundary Test (`tests/test_m3_leakage.py`)
Add an explicit adversarial regression test (`test_anchor_step_blocks_current_and_future_same_episode_transitions`):
1. Populate `EpisodicMemoryStore` with transitions from one training episode `ep0 = ("MiniGrid-DoorKey-5x5-v0", "run0", 0)` at `step_id in {0, 1, 2, 3, 4, 5, 6, 7}` where transitions at `step_id = 3` (`< anchor`), `step_id = 5` (`== anchor`), and `step_id = 7` (`> anchor`) share the **exact same pre-action RGB frame `o` (`cos == 1.0`) and exact same `action_token`**, while `step_id = 3` has `outcome_delta_A` and `step_id = 5, 7` have distinct `outcome_delta_future`.
2. Query with `episode_keys = (ep0,)`, `anchor_steps = torch.tensor([5])`, `exclude_exact_clones = False` (forcing causal rule alone to protect `step_id >= 5`, without clone masking helping!):
   - Assert returned `retrieved_indices` contains ONLY the memory slot for `step_id = 3` (`weights[0, 0] == 1.0`, `valid_mask[0, 1:] == False`, `max_similarity >= 0.999999`) and zero hits from `step_id = 5` or `step_id = 7`.
3. Remove `step_id = 3` (leaving only `step_id = 5` and `step_id = 7` identical-frame matches in `ep0`) and repeat query at `anchor_steps = [5]`:
   - Assert **`valid_mask.any() == False`**, `retrieved_indices == -1`, `weights == 0.0`, and `max_similarity == 0.0` (exact 0 future leaks).

---

## R5 — Corrected `float32` Numerical Stability Tests for `safe_masked_softmax` (Amends V3.1 §3.3)

V3.1 §3.3 cited `[-1e20, -1e20 + 1.0]` and `[+1e30, +1e30 - 2.0]`, which collapse to equal `float32` values (`float32(-1e20 + 1.0) == float32(-1e20)`) because `float32` has 24 mantissa bits ($\text{ulp}(x) \le 1.0$ only for $|x| \le 2^{24}$). Replace §3.3 with strictly representable `float32` tests verified against a **stable `float64` CPU reference** computed from the exact converted `float32` input tensor:

1. **Test invariant for every extreme-logit case:** Construct `logits_f32` directly in `torch.float32`, assert `torch.unique(logits_f32[valid]).numel() >= 2` (confirming values did NOT collapse upon `float32` conversion!), and compute expected reference on CPU in `torch.float64`:
   $$\text{ref}_{64} = \text{safe\_masked\_softmax}_{64}\!\big(\text{logits\_f32.cpu().to(torch.float64)},\; \text{valid\_mask.cpu()}\big)$$
   Assert `torch.allclose(out.cpu(), ref_64.to(torch.float32), atol=1e-6, rtol=1e-5)`.

2. **Replaced & retained test cases (executed on both `device="cpu"` and `device="mps"` where available):**
   - **Very large positive logits (soft non-trivial distribution & overflow-safe extreme):**
     - Soft distribution: `[1000.0, 1001.5, 999.25]` (`> log(finfo.max) ≈ 88.7`; exact `float32`, yields non-trivial `float64` reference `[0.168, 0.753, 0.079]` where naive `exp` is `inf/inf = NaN`) and `[1.0e6, 1.0e6 + 1.0, 1.0e6 - 2.0]` (`< 2^20`, `+1.0`/`-2.0` exact in `float32`).
     - Extreme magnitude saturation: `[1.0e30, 1.0e30 * 0.5]` -> distinct in `float32`, matches `[1.0, 0.0]` (`exp(-5e29) = 0`), zero `NaN`/`Inf`.
   - **Very large negative logits (soft non-trivial distribution & `< -1e9` rejection of V3's buggy floor):**
     - Soft distribution: `[-1000.0, -998.5, -1001.0]` and `[-1.0e6, -1.0e6 + 1.0, -1.0e6 - 2.0]` (deeply below `log(tiny) ≈ -103.3`, exact `float32`, non-trivial probabilities matching `float64` reference, whereas naive `exp` gives `0/0 = NaN`).
     - Extreme negative below `-1e9`: `[-2.0e20, -1.0e20]` -> strictly distinct in `float32` (`-1e20 > -2e20`), asserts exact `[0.0, 1.0]` sum == `1.0` (catches V3's broken `-1e9` floor which returned `[0.0, 0.0]`).
   - **Dirty invalid `NaN` / `±Inf` slots:** `logits[~valid_mask]` set to `float("-inf")`, `float("+inf")`, `float("nan")` -> forward matches `float64` reference on valid slots, backward yields exact `0.0` gradients on all `~valid_mask` slots and finite exact gradients on valid slots.
   - **Non-finite valid-logit rejection:** `NaN` or `±Inf` at a `valid_mask == True` position raises `ValueError`.
   - **Mixed-validity batch, all-invalid rows, empty dimension (`shape[dim] == 0`), and non-last softmax `dim` (`dim = 1` on `[B, M, N]`):** Assert finite outputs, sum `1.0` on valid rows, exact `0.0` outputs AND exact `0.0` backward `logits.grad` on all-invalid / empty cases across both CPU and Apple MPS.

---

## R6 — Explicit `split_tag="online"` Memory Policy (Amends V3.1 §1.1, §1.3, §1.5 & §4)

**Default Policy:** `M3 Phase A` operates **strictly training-memory-only**. Online insertion and online retrieval are **disabled by default** and fail closed (`ValueError`) unless explicitly enabled for closed-loop single-episode deployment.

| Policy Dimension | Explicit Frozen Contract |
|---|---|
| **1. Constructor opt-in flags** | - `EpisodicMemoryStore(..., allow_online_records: bool = False)` (default `False`). Calling `store.add(..., split_tag="online")` raises `ValueError` unless `allow_online_records=True` AND `"online" in allowed_splits`.<br>- `MemoryRetriever(..., allow_online_retrieval: bool = False, allow_online_hit_updates: bool = False)` (both default `False`). |
| **2. Permitted query split** | `mem.split_tag == "online"` is eligible for retrieval **ONLY WHEN** `allow_online_retrieval is True` AND `query_meta.split_tag == "online"`. When `query_meta.split_tag in ("train", "val", "test")`, **every `"online"` entry is hard-masked (`False`)** regardless of `allow_online_retrieval`. |
| **3. Validation & test isolation** | `"val"` and `"test"` transitions can **never** enter `EpisodicMemoryStore` (`split_tag` rejects `"val"`/`"test"`), and `"online"` records can **never** enter `train`/`val`/`test` evaluation (`M3Trainer.train_step` and `M3Trainer.evaluate` strictly keep `allow_online_records=False`, `allow_online_retrieval=False`, and `split_tag in {"train", "val", "test"}`). |
| **4. Single-episode isolation & reset** | Any candidate with `mem.split_tag == "online"` additionally requires **`mem.episode_key == query_meta.episode_keys[b]`** AND **`mem.step_id < query_meta.anchor_steps[b]`** inside `MemoryRetriever` (preventing Episode `i`'s online buffer from leaking into Episode `i + 1`). `EpisodicMemoryStore.clear_online_records()` resets all `"online"` slots cleanly at `env.reset()` without disturbing frozen `"train"` entries. |
| **5. Hit-counter updates** | During `"train"`, `"val"`, and `"test"` queries, `"online"` hit counters never exist or change. During `query_meta.split_tag == "online"` deployment, `hit_count` / `last_used_step` updates stay **`False` by default** and may execute ONLY when both `record_hits=True` and `allow_online_hit_updates=True` on a dedicated non-benchmark deployment store instance (never overwriting the offline `"train"` artifact on disk). |

*(Required leakage regression test added to `tests/test_m3_leakage.py`: assert default `allow_online_records=False` rejects `"online"` inserts, assert `val`/`test` queries mask `"online"` records out even when present, assert `online` Episode 1 records cannot be retrieved during `online` Episode 2, and assert `clear_online_records()` leaves `"train"` records intact.)*

---

## Remaining Unresolved Empirical Parameters (Unchanged from V3.1)

Zero architectural, interface, device, causal, numerical, or online-isolation ambiguities remain. Only the three `M3.3` validation-only experimental hyperparameters documented in [M3_MEMORY_ARCHITECTURE_DESIGN_V3_1.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_MEMORY_ARCHITECTURE_DESIGN_V3_1.md#L800-L805) (`key_grid_size in {2, 4}`, validation-calibrated `sim_floor` / `tau_outcome_dedup`, and post-Phase-A `k >= 1` experiment gate) remain open until `M3.3` runs.
