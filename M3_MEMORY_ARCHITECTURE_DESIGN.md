# ACWL M3 — Memory Architecture Design

**Status:** Design Specification (Pre-Implementation)  
**Branch:** `feat/m2-core-world-model`  
**Base Commit:** `a320131ded760e7e8acb00c64143fc334bb8e192`  
**Prerequisites Verified:** M0/M1 Contracts (`91` passing tests), M2 Core World Model (`0f65094`), Controlled Counterfactual Evaluation (`M2_CONTROLLED_ACTION_EVALUATION.md`, verdict: `partially demonstrated`)

---

## 1. Purpose and Design Motivation

### 1.1 Empirical Gaps Identified in M2

Based on code inspection and the controlled evaluation in [M2_CONTROLLED_ACTION_EVALUATION.md](file:///Users/harshitatolani/Sahil/ml/jepa/M2_CONTROLLED_ACTION_EVALUATION.md), the existing M2 model exhibits three structural bottlenecks that memory directly addresses without hardcoding environment rules:

1. **Short causal horizon (`K = 4`, capped at `max_context_length = 32`):**
   `TemporalContextModule` (`src/acwl/models/encoder.py:206-350`) only observes the last `K` frames. Any interaction that occurred earlier in an episode (e.g., picking up a key `20` steps prior in MiniGrid, gathering/crafting prerequisites in Crafter, or partial observability off-screen in Atari) vanishes once it shifts past `t - K + 1`.
2. **State-unconditional parametric bias (`toggle` error mode):**
   Because `ActionConditionedPredictor.step` (`src/acwl/models/dynamics.py:59-115`) modulates all spatial tokens globally via `action_embed` FiLM, M2 learned an unconditional `toggle` shift (`static toggle h1 = 0.0077–0.0265` on non-door states vs `0.0024` for `action_agnostic`). Non-parametric episodic retrieval of `(state, action) -> outcome` pairs provides state-local evidence for whether an action historically changed the state or was a no-op under visually similar preconditions.
3. **Rapid distribution & rare-event forgetting:**
   Rare, high-information transitions (door openings `0.42%`, key pickups `1.48%`, terminal goal entries `0.0%` in random MiniGrid rollouts; rare achievements in Crafter) are overwhelmed in uniform replay sampling (`65.73%` pixel-identical steps in `MiniGrid-DoorKey-5x5-v0`). Prioritized surprise indexing retains rare causal transitions cleanly.

### 1.2 Information Currently Available to M2 at Timestep `t`

At inference step `t`, strict boundary rules (`AgentObservation` in `src/acwl/contracts/types.py:145-182` and `WorldModel` in `src/acwl/models/world_model.py:64-304`) expose **only**:

| Signal | Source / Symbol | Shape / Type | Availability & Constraints |
|---|---|---|---|
| Current & recent frames | `o_{t-K+1:t}` (`AgentObservation.rgb`) | `uint8 [B, K, H_img, W_img, 3]` | Pixel-only; `160x160x3` MiniGrid, `64x64x3` Crafter, `40x40x3` ToyEnv |
| Goal string (optional) | `AgentObservation.goal` | `str \| None` | Stripped unless `include_goal=True` |
| Online spatial tokens | `v_t = PixelEncoder(o_t)` (`E_phi`) | `float32 [B, N, D]` | `N=100` (`10x10`) for `160x160`; `N=16` (`4x4`) for `64x64`; `D=128` |
| Causal latent context | `z_t = P_rho(C_psi(v_{t-K+1:t}, a_{t-K+1:t-1}, m_ctx))` | `float32 [B, N, D]` | Masked left-padding (`context_mask`), strictly causal `<= t` |
| Action specification | `ActionSpaceSpec` (`n`, `start`, `action_names`) | Discrete `[0, n)` | Runtime-queried (`7` MiniGrid, `17` Crafter, `4` ToyEnv) |
| Candidate actions | `rollout_actions` (`a_{t:t+H-1}`), `action_repeat` | `int64 [B, H]`, `int >= 1` | Mapped to `u_{t+k} = A_eta(a_{t+k}) in R^D` |
| Target encoder (offline / post-step) | `z_target_t = sg(E_xi(o_t))` | `float32 [B, N, D]` | `.eval()`, `requires_grad=False`; never sees future frames during online control |
| **Excluded signals** | `PrivilegedDiagnostics` | Symbolic grid, coords, `achievement_ids` | **Strictly quarantined** from M3 online keys, queries, and model forward pass |

---

## 2. Architecture Overview

M3 is organized as an **orthogonal, non-invasive memory subsystem** layered around the existing M2 `WorldModel` without altering `PixelEncoder`, `ActionEncoder`, `ActionConditionedPredictor`, EMA target updates, or `masked_huber_prediction_loss`.

```mermaid
flowchart TB
    OBS["AgentObservation (o_t, a_prev, r_prev, step_id)"] --> ENC["M2 Online Pipeline (E_phi -> C_psi -> P_rho) z_t (N x D)"]
    OBS --> TARGET["M2 EMA Target (E_xi, no_grad) z_target_t (N x D)"]

    ENC --> WM["WorkingMemoryBuffer (In-Episode Ring + Salience Summary)"]
    WM -->|"causal context <= t"| ENC
    WM -->|"episode summary h_wm_t (D)"| BRIDGE["MemoryConditionedBridge (Zero-Init Gated Residual Adapter)"]

    ENC -->|"query key q_t = Norm(pool(z_t)), u_t"| RET["MemoryRetriever (Env/Split Guard + State/Action Top-M)"]
    EM["EpisodicMemoryStore (Bounded Key-Value Buffer + Surprise Index)"] <-->|"Top-M outcomes (delta_z_m, r_m, alpha_m)"| RET
    RET -->|"weighted memory delta + confidence gate"| BRIDGE

    ENC --> PRED["M2 Dynamics Rollout (F_theta) z_hat_(t+1..t+H)"]
    ACT["ActionEncoder (A_eta) u_(t+k)"] --> PRED
    PRED --> BRIDGE
    BRIDGE --> OUT["Memory-Conditioned Prediction z_hat_mem (B x H x N x D)"]

    TARGET -->|"post-step real o_(t+1)"| SURP["SurpriseScorer (Normalized Huber Error + Latent Delta)"]
    OUT -->|"post-step comparison"| SURP
    SURP -->|"salience and surprise_t"| WM
    SURP -->|"insert if novel or surprising"| EM
```

---

## 3. Component Responsibilities

### 3.1 Working Memory (`WorkingMemoryBuffer`, `src/acwl/memory/working.py`)
- **Purpose:** Retain in-episode interaction history beyond `TemporalContextModule`'s `K = 4` (`max_context_length = 32`) frame cap and carry slow-changing episode context (e.g., whether an irreversible interaction occurred `25` steps ago).
- **Behavior:**
  - Stores a bounded per-episode chronological ring buffer of `W_max` recent slots (configurable, default `W_max = 64`).
  - Maintains two outputs at step `t`:
    1. **Exact short context window (`K` frames + `K - 1` actions)** formatted cleanly for `WorldModel.encode_context(...)` with causal left-padding (`context_mask`).
    2. **Causal episode salience summary (`h_wm_t in R^D`)**: an exponential / surprise-gated aggregation over earlier in-episode slots `[0 .. t - K]` (`h_wm_t = sum_{j <= t-K} beta_j * Proj(pool(z_j), u_j)` where `beta_j` weights steps with high `surprise_j` or non-zero `r_j`), detached from future episodes.
- **Lifecycle rule:** Cleared **completely** on `adapter.reset()` (`episode_id` boundary) so zero working-memory state leaks across episodes.

### 3.2 Surprise & Prediction-Error Scorer (`SurpriseScorer`, `src/acwl/memory/surprise.py`)
- **Purpose:** Quantify how unexpected transition `(o_t, a_t) -> o_{t+1}` was relative to the world model's own prediction, strictly **post-transition** (never peeking at `o_{t+1}` before `a_t` executes).
- **Computed scalars:**
  - `pred_error_t = mean_{N,D}[SmoothL1(LayerNorm(z_hat_{t+1}), LayerNorm(sg(E_xi(o_{t+1}))))]` (reusing M2's normalized Huber metric).
  - `latent_delta_t = ||sg(E_xi(o_{t+1})) - sg(E_xi(o_t))||_2 / sqrt(N * D)` (distinguishes active transitions from zero-change no-ops in representation space without pixel heuristics or env-specific labels).
  - Running exponential statistics `(mu_err, sigma_err)` per `env_id`:
    $$\text{surprise}_t = \max\left(0,\; \frac{\text{pred\_error}_t - \mu_{\text{err}}}{\max(\sigma_{\text{err}}, \epsilon_{\text{err}})}\right)$$
- **Insertion priority score:** `salience_t = surprise_t + lambda_rew * |r_t| + lambda_term * float(terminated_t) + lambda_chg * latent_delta_t`.

### 3.3 Episodic Memory Store (`EpisodicMemoryStore`, `src/acwl/memory/episodic.py`)
- **Purpose:** Persistent, cross-episode, bounded key-value store indexing past interaction outcomes `(state_key, action) -> outcome` alongside provenance pointers (`(env_id, run_id, episode_id, step_id)`) for offline replay linkage and M6 mechanics discovery.
- **Domain isolation:** Enforces strict `(env_id, action_space_signature)` partitioning and explicit `split_tag` (`"train"` / `"eval_only"` / `"online"`) so training/evaluation episode splits (`EpisodeKey`) can **never** leak validation or test frames into training-time retrieval.
- **Compact representation:** Stores spatially pooled/downsampled latent outcome deltas (`N_mem x D`, e.g., `2x2` or `1x1` pooled `delta_z` rather than full `100x128` raw tokens) so `4,096` memories consume `< 12 MB` RAM on CPU or MPS (`16x` smaller than unpooled `160x160` MiniGrid token grids) and generalize directly across `MiniGrid` (`160x160`), `Crafter` (`64x64`), and `Atari`.

### 3.4 Similarity & Relevance Retriever (`MemoryRetriever`, `src/acwl/memory/retriever.py`)
- **Purpose:** Given current latent state `z_t` (or rollout intermediate `z_hat_{t+k}`) and candidate action `a_{t+k}`, filter eligible entries and score Top-`M` relevant experiences.
- **Strict no-leakage invariants:**
  1. Same `env_id` and matching `num_actions`.
  2. Never retrieve entries from excluded splits (`exclude_episode_keys`), current/future steps of the same episode (`not (key == cur_ep and step_id >= cur_step)`), or stale `encoder_version` entries without re-encoding.
  3. Uses only `AgentObservation`-derived latents (`PrivilegedDiagnostics` never enters keys or filters).

### 3.5 Memory Conditioning Bridge (`MemoryConditionedBridge`, `src/acwl/models/memory_bridge.py` — Deferred to M3 Implementation)
- **Purpose:** Condition future latent predictions on retrieved episodic memories and working-memory summary `h_wm_t` **without modifying M2's `WorldModel` weights or equations when disabled**.
- **Mechanism:** Zero-initialized gated cross-attention / residual correction on `z_t` and `z_hat_{t+1}` (Section 6), ensuring exact backward identity equivalence (`gate = 0` or empty memory == unmodified M2 `WorldModel`).

---

## 4. Data Schemas

All new M3 structures align with `EpisodeKey = tuple[str, str, int]`, `AgentObservation`, `ActionSpaceSpec`, and `TransitionRecord` metadata.

```python
@dataclass(frozen=True)
class WorkingMemorySlot:
    """In-episode working-memory entry for step t (strictly cleared on reset)."""
    step_id: int                      # >= 0, monotonically increasing within episode
    obs_frame_id: str                 # Content-addressed sha256_* matching storage.py
    z_pooled: torch.Tensor            # float32 [D], L2-normalized pooled E_phi / z_t
    z_grid_compact: torch.Tensor      # float16 [N_mem, D] (e.g. N_mem=4 via 2x2 adaptive pool)
    action_token: int | None          # Action taken FROM step_id (None while at terminal/current pre-step)
    action_repeat: int                # >= 1 (Atari/frame-skip compatibility)
    reward: float                     # 0.0 pre-step, scalar r_t post-step
    pred_error: float                 # Normalized Huber error of predicting t+1
    surprise: float                   # Standardized surprise score >= 0.0

@dataclass(frozen=True)
class EpisodicMemoryRecord:
    """Bounded persistent cross-episode experience record (zero PrivilegedDiagnostics)."""
    memory_id: str                    # Deterministic hash / monotonic ID
    env_id: str                       # Domain guard (never mix MiniGrid & Crafter keys)
    episode_key: EpisodeKey           # (env_id, run_id, episode_id) provenance pointer
    step_id: int                      # Step index inside episode_key
    obs_frame_id: str                 # Enables lazy re-encoding if E_xi updates
    next_obs_frame_id: str
    state_key: torch.Tensor           # float32 [D], L2-normalized pooled E_xi(o_t)
    action_token: int                 # Discrete token in [0, ActionSpaceSpec.n)
    action_embed_ref: torch.Tensor    # float16 [D], cached A_eta(a_t) at insertion (optional for continuous ext.)
    action_repeat: int                # >= 1
    outcome_delta_compact: torch.Tensor  # float16 [N_mem, D], pooled sg(E_xi(o_{t+1}) - E_xi(o_t))
    outcome_pooled: torch.Tensor      # float16 [D], L2-normalized pooled E_xi(o_{t+1})
    reward: float
    terminated: bool                  # True MDP termination (never relabeled from truncated)
    truncated: bool
    pred_error: float                 # Model error at insertion time
    surprise: float                   # Standardized surprise at insertion time
    salience: float                   # Composite insertion/retention priority
    encoder_step: int                 # Tracks E_xi EMA step for staleness check
    hit_count: int = 0                # Retrieval frequency counter
    last_used_step: int = 0           # Global step for LRU tie-breaking

@dataclass(frozen=True)
class RetrievedMemoryBatch:
    """Batched Top-M retrieval output aligned to [B, H] rollout queries."""
    outcome_deltas: torch.Tensor      # float32 [B, H, M, N_mem, D]
    weights: torch.Tensor             # float32 [B, H, M], softmax over valid entries (0 if unretrieved)
    valid_mask: torch.Tensor          # bool [B, H, M]
    max_similarity: torch.Tensor      # float32 [B, H], confidence gating signal in [-1, 1]
    mean_surprise: torch.Tensor       # float32 [B, H]
```

**Memory budget estimate:** At `D = 128`, `N_mem = 4` (`2x2` spatial quadrants matching top/bottom/left/right scene layout), each `EpisodicMemoryRecord` uses `~2.6 KB` (`128*4` bytes `state_key` + `4*128*2` bytes `outcome_delta_compact` + `128*2*2` bytes vectors/embeddings). A store of `C_ep = 4,096` entries occupies **`~10.6 MB`**, supporting exact vectorized PyTorch cosine similarity search in `< 0.5 ms` per batch on CPU or MPS without external vector-DB infrastructure (`FAISS`, etc.).

---

## 5. Information Flow & Retrieval Algorithm

### 5.1 Online Step & Multi-Step Rollout Information Flow

1. **Before action selection / rollout at step `t`:**
   - M2 encodes recent `WorkingMemoryBuffer` frames `o_{t-K+1:t}` -> `v_{t-K+1:t}` -> `z_t in R^{B x N x D}`.
   - `WorkingMemoryBuffer` provides detached episode salience summary `h_wm_t in R^{B x D}` capturing earlier high-surprise steps `0..t-K` in the current episode.
   - For each rollout step `k = 0 .. H-1` starting from `z_hat_t = z_t`:
     - M2 predicts base next state `z_hat_base = F_theta(z_hat_{t+k}, A_eta(a_{t+k}))`.
     - **Query formation:** `q_{t+k} = L2Norm(mean_n(z_hat_{t+k})) in R^{B x D}`, paired with discrete token `a_{t+k}` (or `A_eta(a_{t+k})`).
     - **Retrieval:** `MemoryRetriever` fetches Top-`M` memories `R_{t+k}` matching `(q_{t+k}, a_{t+k})`.
     - **Conditioning:** `MemoryConditionedBridge` produces gated residual delta `Delta_mem(z_hat_base, h_wm_t, R_{t+k})` scaled by confidence gate `g(max_sim)`.
     - **Next rollout state:** `z_hat_{t+k+1} = z_hat_base + Delta_mem`.
2. **After real environment step `(o_t, a_t) -> (o_{t+1}, r_t, term_t, trunc_t)`:**
   - Compute `z_target_{t+1} = sg(E_xi(o_{t+1}))`.
   - `SurpriseScorer` computes `pred_error_t`, `surprise_t`, `latent_delta_t`, and updates `(mu_err, sigma_err)`.
   - Append post-step slot to `WorkingMemoryBuffer` (and clear working memory if `term_t or trunc_t`).
   - Evaluate `EpisodicMemoryStore` insertion criteria (Section 7).

### 5.2 Retrieval Algorithm

Given batched query state `q in R^D` (normalized), query action token `a_q` (and embedding `u_q`), active memory keys `K_mem in R^{L x D}`, action tokens `A_mem in Z^L`, action embeddings `U_mem in R^{L x D}`, standardized surprises `S_mem in R^L`, and eligibility mask `E_mask in {True, False}^L` (enforcing `env_id`, split isolation, and causal `step_id` guard):

1. **State similarity:** `sim_state = K_mem @ q` (`[-1, 1]^L`).
2. **Action match relevance:**
   - Discrete mode (`MiniGrid`, `Crafter`, `Atari`): `sim_action = lambda_exact * 1[A_mem == a_q] + (1 - lambda_exact) * cosine(U_mem, u_q)` (so exact action matches dominate, while related actions share smooth fallback only if no exact match exists or when extended to continuous actions in M8).
   - Combined state-action match: `match_score = w_state * sim_state + w_act * sim_action`, hard-masked to `-inf` where `~E_mask` or `sim_state < sim_floor` (e.g., `sim_floor = 0.50`, preventing hallucinated retrieval from unrelated rooms/games!).
3. **Salience tie-breaker / relevance adjustment:**
   $$\text{score}_i = \text{match\_score}_i + w_{\text{surp}} \cdot \tanh(S_{\text{mem}, i}) - w_{\text{rec}} \cdot \text{normalized\_age}_i$$
   *(All weights `[PROPOSAL]`: initial default `w_state=0.65, w_act=0.35, w_surp=0.05, w_rec=0.0`, preserving `w_surp=0` ablation.)*
4. **Top-`M` selection & gating:**
   - Select top `M` indices (`M = 4` default) by `score`.
   - Attention weights `alpha = softmax(score_topM / temp)` (explicitly zeroed when fewer than `1` eligible memory passes `sim_floor`).
   - Compute confidence gate input `max_similarity = max_m(sim_state_topM)` so downstream conditioning suppresses memory contribution when `max_similarity` is low.

---

## 6. Integration Points with M2 (Zero M2 Modification Guarantee)

M3 preserves every M2 contract and training objective untouched:

1. **No changes to `src/acwl/models/{encoder,action_encoder,dynamics,world_model}.py`:**
   - Existing `WorldModel`, `WorldModel.forward`, `WorldModel.ema_update`, `M2Trainer`, `ReplaySequenceSampler`, and `masked_huber_prediction_loss` remain completely intact.
   - M3 lives in a new wrapper class `MemoryAugmentedWorldModel(nn.Module)` (e.g. `src/acwl/models/memory_world_model.py` + `src/acwl/memory/*`) that **holds** an existing `WorldModel` instance as a submodule (`self.base_model: WorldModel`).
2. **Zero-init gated residual conditioning (`MemoryConditionedBridge`):**
   - **Pre-rollout working-memory residual (optional):**
     $$z'_t = z_t + \tanh(\alpha_{\text{wm}}) \cdot \text{Linear}_{D \to D}(h_{\text{wm}, t}).\text{unsqueeze}(1)$$
   - **Step-`k` episodic outcome conditioning:**
     - Broadcast retrieved compact delta `m_{t+k} = sum_{m=1}^M alpha_m * delta_z_m in R^{N_mem x D}` back to `[N, D]` via `Upsample` / spatial cross-attention (`Q = LayerNorm(z_hat_base)` `[N, D]`, `KV = Top-M outcomes` `[M * N_mem, D]`).
     - Gate via learned confidence scalar `g_conf = sigmoid(w_g * max_sim + b_g)` and zero-initialized residual scale `alpha_mem`:
       $$\hat{z}^{\text{mem}}_{t+k+1} = \hat{z}^{\text{base}}_{t+k+1} + \tanh(\alpha_{\text{mem}}) \cdot g_{\text{conf}} \cdot \text{MLP}_{\text{bridge}}\!\big(\text{CrossAttn}(\hat{z}^{\text{base}}_{t+k+1}, R_{t+k})\big)$$
   - **Invariant:** Initializing `alpha_wm = 0.0` and `alpha_mem = 0.0` guarantees that at step `0` (or whenever memory is empty/ablated), `MemoryAugmentedWorldModel` matches M2 `WorldModel` **bit-for-bit**.
3. **Training data integration (`ReplaySequenceSampler`):**
   - During batched training over `EpisodeReplayStore`, retrieval queries use `EpisodicMemoryStore` populated strictly from the **`train_keys` split** with causal index guard excluding the query's own `(episode_key, step_id)` (leave-one-out / prior-step masking), preventing trivial identity copy of the target step!
4. **Checkpointing compatibility:**
   - `save_checkpoint` / `load_checkpoint` (`src/acwl/training/checkpoint.py`) work cleanly on `MemoryAugmentedWorldModel` via `state_dict()`, while `EpisodicMemoryStore` saves separately to its own directory (`memory/index.json` + `.pt`/`.npz` tensors via atomic `temp + fsync + os.replace`) so M2 model checkpoints remain clean and interchangeable.

---

## 7. Memory Lifecycle: Insertion, Retrieval, Updating, Capacity, and Eviction

| Lifecycle Stage | Policy & Invariants |
|---|---|
| **Insertion** | Triggered strictly **post-step** once `o_{t+1}` is observed. Candidate `(s_t, a_t -> o_{t+1})` is inserted if **any** holds: (a) store utilization `< 50%` capacity, (b) `surprise_t >= tau_insert` (novel error), (c) `r_t != 0` or `terminated_t == True`, or (d) nearest existing entry in `(state_key, a_t)` has `sim_state < tau_dedup` (e.g. `0.97`). Prevents flooding memory with `65%` identical no-op frames while keeping at least one representative no-op exemplar per distinct state! |
| **Retrieval** | Online inference & validation retrieve **read-only** from frozen/training episodic store + active episode working memory (`eval()`, `torch.no_grad()` on `EpisodicMemoryStore` & `E_xi`, zero mutation of train memory from validation observations unless an explicit *online adaptation* protocol is being tested and reset afterward). |
| **Updating & Encoder Drift Handling** | **Critical risk:** If `E_phi` / `E_xi` are still training via EMA, older stored `state_key` / `outcome_delta_compact` vectors drift away from live `E_xi(o)`. Two supported modes: **(Mode 1 — Recommended initial M3):** Freeze `WorldModel` (`E_phi, E_xi, C_psi, P_rho, A_eta, F_theta`) at M2 checkpoint and train only `WorkingMemory` + `MemoryConditionedBridge`, eliminating encoder drift completely. **(Mode 2 — Joint fine-tuning):** Store `(episode_key, obs_frame_id, next_obs_frame_id)` and periodically re-encode stale entries (`encoder_step` lag `> refresh_interval`) lazily from `EpisodeReplayStore.get_frame(...)`. On matching hits, update `hit_count += 1` and `last_used_step = global_step`. |
| **Capacity Limits** | `WorkingMemoryBuffer`: fixed ring buffer `W_max` (default `64` steps per episode). `EpisodicMemoryStore`: fixed hard cap `C_ep` (default `4,096` entries per `env_id`), zero unbounded list growth. |
| **Eviction Policy** | When `len == C_ep`, partition into protected diversity slots (`25%` lowest hit/similarity redundancy to preserve coverage across rare state-action buckets) and evict from the remaining `75%` by lowest **retention priority** `prio_i = w_s * surprise_i + w_u * log(1 + hit_count_i) + w_rew * (|r_i| > 0 or term_i) - w_lru * age_norm_i`. Additionally, near-duplicate collisions (`sim_state >= tau_dedup` and same `action_token`) merge/overwrite in place via moving-average update rather than allocating a new slot. |

---

## 8. How M3 Memory Supports M4 Planning and M6 Mechanics Discovery

1. **M4/M5 MPC Planning (`J(A)` in `docs/02_MATHEMATICAL_SPEC.md` §7):**
   - Working memory tracks multi-step episode history longer than `K = 4` (e.g., remembering earlier object interactions across rooms or inventory states in Crafter), stabilizing `z_t` before planning begins.
   - Episodic retrieval during candidate rollout `A = (a_t, ..., a_{t+H-1})` anchors `z_hat_{t+k}` to empirically observed consequences in similar states (correcting unconditional parametric errors like M2's static `toggle` shift before `R_omega`, `T_chi`, `V_omega` score `J(A)`).
   - High retrieval distance (`1 - max_similarity`) cleanly signals out-of-distribution imagined states without falsely conflating training loss with epistemic uncertainty (complementing M5 ensemble disagreement).
2. **M6 Causal Mechanics Discovery (`(subject, action, object, context, effect, confidence, evidence IDs)` in `02` §9):**
   - Every `EpisodicMemoryRecord` records `(episode_key, step_id, obs_frame_id, next_obs_frame_id)` alongside `action_token`, `outcome_delta_compact`, `reward`, `terminated`, and `surprise`.
   - Grouping retrieved records for a single action `a` by bimodal `outcome_delta_compact` clusters (e.g., `toggle` producing large localized `delta_z` + `reward=0` vs near-zero `delta_z`) directly supplies candidate intervention hypotheses and exact `evidence_ids` for controlled intervention verification in M6 — without hardcoding keys, doors, walls, or Crafter recipes.

---

## 9. Compatibility with Future Environments (MiniGrid, Crafter, Atari)

| Requirement | M3 Compatibility Mechanism |
|---|---|
| Varying RGB resolution | `PixelEncoder(..., target_grid_size=...)` produces `[B, N, D]`; `EpisodicMemoryStore` stores adaptive pooled `[N_mem, D]` (`2x2`), decoupling memory record dimensions completely from `160x160` MiniGrid vs `64x64` Crafter (`docs/03` §7) vs `84x84`/`210x160` Atari (`docs/03` §8). |
| Varying discrete action spaces | Queries `ActionSpaceSpec.n` at runtime (`7` MiniGrid, `17` Crafter, `4–18` Atari) and partitions stores by `env_id` + `action_space` signature; never assumes 7 MiniGrid actions or fixed names. |
| `action_repeat` / frame-skip | Stores `action_repeat` in `WorkingMemorySlot` & `EpisodicMemoryRecord` (`M1`/`docs/03` §5) and matches queries consistently under identical wrapper configs. |
| Partial observability & long episodes | Crafter survival/crafting loops span `100s–1,000s` of steps with spatial inventory cues; `WorkingMemoryBuffer` (`W_max=64`) + `EpisodicMemoryStore` (`4,096`) scale in `O(1)` RAM per step rather than scaling `TemporalContextModule` attention quadratically over `K`. |
| Privileged isolation | Enforces pixel-only `AgentObservation`; Crafter `achievement_ids` and MiniGrid symbolic grids never enter memory keys or retrieval filters (`PrivilegedDiagnostics` quarantined). |

---

## 10. Training Requirements, Metrics, and Ablations

### 10.1 Training Protocol (Preserving M2 Objective)
- **Objective:** Keep `masked_huber_prediction_loss` + `one_step_weight * L_1step` + optional `vicreg_collapse_regularizer` (`docs/02_MATHEMATICAL_SPEC.md` §4) identical. **Do not add pixel reconstruction losses or LLM losses.**
- **Recommended Phase-1 M3 Training Schedule (`[PROPOSAL — provisional]`):**
  1. Load verified M2 checkpoint (`WorldModel`), freeze `online_encoder`, `target_encoder`, `context_module`, `action_encoder`, and `predictor`.
  2. Populate `EpisodicMemoryStore` using **only the training episode split** (`train_keys`).
  3. Train only `WorkingMemory` projection + `MemoryConditionedBridge` (`AdamW`, `lr = 3e-4`, `100–600` steps) using leave-one-out retrieval masking (`(episode_key, step_id)` exclusion so a step can never retrieve itself!).
  4. **(Optional Phase-2 joint fine-tune ablation):** Unfreeze `F_theta` / `C_psi` at `0.1x` LR with `EpisodicMemoryStore` lazy refresh enabled, comparing strictly against the frozen-M2-backbone protocol.

### 10.2 Required Evaluation Metrics & Mandatory Ablations

Every M3 evaluation must reuse the M2 metrics (`val_loss`, per-horizon `h1..h4`, `h1_dynamic`, `h1_static`, per-action `h1`, `action_shuffled`, `effective_rank`, counterfactual pairwise/top-1 ranking on [M2_CONTROLLED_ACTION_EVALUATION.md](file:///Users/harshitatolani/Sahil/ml/jepa/M2_CONTROLLED_ACTION_EVALUATION.md)) **plus memory-specific diagnostics**:
- **Memory metrics:** `retrieval_hit_rate` (% queries passing `sim_floor`), `mean_top1_similarity`, `gate_activation_mean` (`g_conf * tanh(alpha_mem)`), `static_toggle_h1` error (specifically tracking whether retrieval cures M2's unconditional `toggle` bias!), `long_horizon_context_accuracy` (`> K` step recall checks, e.g., door-key status `15+` steps after pickup), and retrieval latency (`ms/batch`).
- **Mandatory ablations (all on identical `EpisodeKey` / `starting_state_id` splits across `>= 3` seeds):**
  1. **`no_memory` (M2 baseline):** unmodified M2 `WorldModel` (`alpha_wm = alpha_mem = 0`).
  2. **`working_memory_only`:** `WorkingMemoryBuffer` active, `EpisodicMemoryStore` disabled.
  3. **`episodic_uniform_no_surprise`:** `EpisodicMemoryStore` with uniform FIFO insertion/eviction (`w_surp = 0`, `tau_insert = 0`) vs **`episodic_surprise_prioritized`** (testing whether surprise storage actually helps!).
  4. **`retrieval_shuffled_control`:** randomly permute retrieved `outcome_deltas` across the batch at eval time (proving conditioning uses *relevant* retrieved content rather than a constant bias!).
  5. **`online_eval_memory_accumulation` vs `frozen_train_memory`:** separate online within-episode discovery benefit from offline training-set retrieval.

---

## 11. Risks, Failure Modes, and Mitigations

| Risk / Failure Mode | Impact | Concrete Mitigation |
|---|---|---|
| **Trivial self-copy / target leakage during training** | Model achieves near-zero train loss by retrieving exact `(episode_key, step_id)` from memory, failing completely on held-out episodes | Hard-mask `episode_key == cur_ep and step_id >= cur_step` during all queries; keep train & val memory splits strictly disjoint; run `retrieval_shuffled_control` and held-out `starting_state_id` validation |
| **Representation drift invalidating stored keys/deltas** | Retrieval degrades silently if `E_phi`/`E_xi` keep moving during training | Phase-1 freezes M2 backbone while training `MemoryConditionedBridge`; Phase-2 stores `encoder_step` and refreshes stale keys lazily from `EpisodeReplayStore` |
| **Hallucinated / low-similarity retrieval hurting predictions** | Irrelevant memories inject noise (worse than `action_agnostic`) | Similarity floor (`sim_floor`) + confidence gate `sigmoid(...)` + zero-init residual gate `alpha_mem` so model ignores low-confidence hits |
| **Spurious positive-feedback "confirmation bias"** | Relying on predicted `z_hat_{t+k}` to query memory compounds errors if `z_hat` drifts | Only apply `tau_dedup`/`sim_floor` strictly; evaluate open-loop horizon degradation `h1..h4` with vs without step-`k` re-querying (`k=1` vs `k=2..4`) |
| **Memory bloat & latency bottlenecks on CPU/MPS** | Large `100x128` arrays blow RAM or slow training loops | Compact `float16 [N_mem=4, D=128]` deltas (`~2.6 KB/entry`), `C_ep <= 4096` hard cap (`~10.6 MB`), vectorized PyTorch matmul retrieval (`O(L * D)`) |
| **Assuming retrieval equals causal understanding** | High similarity match on `80` repeated BFS layouts may just memorize layouts (`effective_rank = 4.33`) | Evaluate strictly on held-out environment seeds/layouts (`train_val_starting_state_split` + zero-shot generalization), dynamic counterfactual ranking, and `retrieval_shuffled_control` |

---

## 12. Small-Task Implementation Plan (M3 Execution Roadmap)

Each task is scoped as an independent, testable vertical slice with explicit gate tests:

1. **Task M3.1 — Memory Schemas & Bounded `WorkingMemoryBuffer`:**
   - Implement `WorkingMemorySlot`, `WorkingMemoryBuffer` (chronological ring buffer, reset clearing, causal salience summary `h_wm_t`).
   - Tests: strict reset clearing, zero future step access, causal window extraction parity with `ReplaySequenceSampler`, `bool`/invalid type rejection.
2. **Task M3.2 — `SurpriseScorer` & Post-Step Insertion Rules:**
   - Implement normalized Huber prediction error + `latent_delta` surprise standardization (`CPU` and `MPS` `_accum_dtype` safe).
   - Tests: numerical equivalence to `losses.py`, zero pre-step `o_{t+1}` access, monotonic response to injected prediction error spikes.
3. **Task M3.3 — `EpisodicMemoryStore` & `MemoryRetriever`:**
   - Implement bounded `C_ep` store, `env_id` / split isolation, deduplication, eviction (diversity quota + priority score), vectorized Top-`M` retrieval, and atomic persistence.
   - Tests: zero train/val `EpisodeKey` leakage, leave-one-out self-exclusion, deterministic eviction & save/load round-trip, `sim_floor` returning empty masks cleanly, `< 1ms` retrieval benchmark at `C_ep = 4,096`.
4. **Task M3.4 — `MemoryConditionedBridge` & `MemoryAugmentedWorldModel`:**
   - Implement zero-init gated cross-attention residual bridge wrapping unmodified M2 `WorldModel`.
   - Tests: exact `0.0` output diff vs M2 `WorldModel` at initialization and with empty memory, gradient flow strictly into bridge parameters when M2 backbone is frozen, shape invariance across `160x160` MiniGrid and `64x64` synthetic Crafter inputs.
5. **Task M3.5 — Trainer / Experiment Pipeline & Controlled Counterfactual Ablations:**
   - Add `M3Config` (under `src/acwl/config.py`) and counterfactual + long-horizon MiniGrid evaluation scripts running all 5 mandatory ablations (`no_memory`, `working_only`, `episodic_uniform`, `episodic_surprise`, `retrieval_shuffled_control`) across `>= 3` seeds on MPS/CPU.
   - Gate: Report honest outcomes on `static_toggle_h1`, `distinct_outcome_top1`, `effective_rank`, and long-horizon (`> K`) delayed-cue tasks (`MiniGrid-DoorKey` pickup->door lag) before claiming any M3 advantage.

---

## 13. Technical Feasibility Recommendation

**Recommendation: FEASIBLE — proceed to M3 Task M3.1–M3.5 using the existing ACWL codebase without modifying M2 architecture or objectives.**

Every prerequisite needed for this design already exists and is verified on `feat/m2-core-world-model` (`a320131`, `91` passing tests):
- `AgentObservation` and `PrivilegedDiagnostics` enforce strict pixel-only separation at runtime (`src/acwl/contracts/types.py`).
- `EpisodeReplayStore` and `EpisodeKey = (env_id, run_id, episode_id)` already provide O(1) content-addressed frame loading (`obs_frame_id`), canonical non-crossing splits, and provenance IDs for memory indexing/lazy refresh.
- `WorldModel` cleanly separates `E_phi`, `E_xi`, `C_psi`, `P_rho`, `A_eta`, and `F_theta`, allowing `MemoryAugmentedWorldModel` to wrap `WorldModel` with zero edits to M2 modules.
- `src/acwl/data/counterfactual.py` already provides the controlled identical-starting-state MiniGrid harness needed to verify whether episodic memory cures M2's state-unconditional `toggle` bias (`0.0077–0.0265`) and boosts counterfactual top-1 ranking (`0.4069`) without hardcoding domain rules.
- MPS `float32` accumulation (`_accum_dtype`) delivers `~0.12s–0.28s/step` on Apple Silicon, keeping `3`-seed M3 ablation suites under `~15–20` minutes on the available hardware.
