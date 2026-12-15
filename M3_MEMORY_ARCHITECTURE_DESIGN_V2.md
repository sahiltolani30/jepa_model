# ACWL M3 — Memory Architecture Design V2 (Pre-Implementation Specification)

**Status:** Revised Architecture Specification (Addressing Independent Review R1–R5)  
**Branch:** `feat/m2-core-world-model`  
**M2 Code & Evaluation Baseline:** `a320131ded760e7e8acb00c64143fc334bb8e192`  
**Prior Documents Preserved:** [M3_MEMORY_ARCHITECTURE_DESIGN.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_MEMORY_ARCHITECTURE_DESIGN.md), [M3_INDEPENDENT_ARCHITECTURE_REVIEW.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_INDEPENDENT_ARCHITECTURE_REVIEW.md)  

---

## Scope & Prioritization Decision

Per the V2 revision mandate and [M3_INDEPENDENT_ARCHITECTURE_REVIEW.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_INDEPENDENT_ARCHITECTURE_REVIEW.md):

1. **Minimal Episodic-Memory Experiment First (`M3 Phase A`):** The primary objective of the first M3 implementation is to answer one falsifiable scientific question cleanly: **Does retrieving relevant past `(state, action, outcome)` experiences improve the existing M2 model's predictions on genuinely held-out situations** (specifically curing M2's unconditional `toggle` bias and improving counterfactual action discrimination)?
2. **`WorkingMemoryBuffer` Deferred (`R4`):** Because [`TemporalContextModule`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/encoder.py#L206-L350) already implements causal attention up to `max_context_length = 32` without modifying M2 code, custom in-episode `WorkingMemoryBuffer` summarization is **deferred to a conditional later stage (`M3 Phase B`)**, triggered only if experiments prove `K <= 32` is insufficient on long-horizon delayed-cue tasks.
3. **M2 Preservation Guarantee:** Existing M2 source files (`src/acwl/models/{encoder,action_encoder,dynamics,world_model}.py`, `src/acwl/training/{trainer,dataset,losses,ema,metrics,checkpoint}.py`) and M2 training objectives remain **100% unmodified**. M3 integrates via dedicated wrapper and trainer modules (`M3SequenceBatch`, `M3Trainer`, `MemoryAugmentedWorldModel`).

---

## Resolution of Independent Review Findings (R1–R5)

### R1 — Training, Wrapper Delegation, Gradients, EMA, and Checkpointing
- **Original problem:** V1 claimed `M2Trainer`, `ReplaySequenceSampler`, and `save_checkpoint`/`load_checkpoint` could remain intact while also requiring `(episode_keys, step_ids)` retrieval isolation, top-level M2 attribute hooks, and working-memory history. In reality, [`M2SequenceBatch`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/dataset.py#L16-L28) omits frame IDs and pre-window history; [`M2Trainer.train_step`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/trainer.py#L248-L255) never passes `episode_keys` or `step_ids` to `world_model(...)`; [`M2Trainer`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/trainer.py#L194-L235) expects top-level `action_encoder`, `target_encoder`, `online_parameters()`, and `ema_update()`; and [`load_checkpoint`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/checkpoint.py#L125-L133) enforces exact key equality.
- **Proposed solution:** Keep `M2SequenceBatch`, `ReplaySequenceSampler`, `M2Trainer`, and `WorldModel` untouched; introduce `M3SequenceBatch`, `M3ReplaySampler` (`src/acwl/training/m3_dataset.py`), `M3Trainer` (`src/acwl/training/m3_trainer.py`), and `MemoryAugmentedWorldModel` (`src/acwl/models/memory_world_model.py`) with explicit top-level property delegation (`base_model`, `target_encoder`, `action_encoder`, `online_parameters()`, `ema_update()`), an explicit `load_m2_backbone(...)` initializer, and dual-mode freeze/EMA rules (frozen `base_model` default; optional slow fine-tuning Mode 2).
- **Why it resolves the problem:** Eliminates silent trainer/batch mismatches, enforces causal/sibling metadata forwarding during training, guarantees bit-for-bit M2 checkpoint compatibility via `load_m2_backbone`, and supports exact save/reload of full M3 weights via existing `save_checkpoint`/`load_checkpoint`.
- **How it will be tested:** (1) Initialize `MemoryAugmentedWorldModel` via `load_m2_backbone(m2_ckpt)` and assert `max_abs_diff == 0.0` vs original M2 `WorldModel` with `alpha_mem == 0.0` and with empty memory; (2) assert `target_encoder` stays `.eval()`/`requires_grad=False`/`grad=None` under both frozen-backbone and Mode-2 fine-tune `M3Trainer.train_step`; (3) assert frozen `base_model` receives `grad=None` / unchanged weights while `MemoryConditionedBridge` updates; (4) verify full M3 `save_checkpoint`/`load_checkpoint` round-trip inference parity (`max_abs_diff == 0.0`).

### R2 — Spatially Preserving Keys (`2x2` vs `4x4`), `float32` Storage, and `action_repeat` Matching
- **Original problem:** V1's global mean-pooled `state_key = L2Norm(mean_n(E_xi(o_t)))` destroyed local spatial preconditions (door vs wall vs key in MiniGrid's `10x10` token grid; bottom inventory HUD in Crafter's `4x4` grid), causing `tau_dedup = 0.97` to merge opposite dynamics. Additionally, V1 mixed unnormalized `F_theta` rollout outputs with `LayerNorm`-ed `E_xi` keys and compressed deltas to `float16` despite `~1e-4` counterfactual margins.
- **Proposed solution:** Replace single-vector mean keys with normalized **`LayerNorm`-aligned spatial patch keys**: apply `F.layer_norm(tokens, (D,))`, apply `AdaptiveAvgPool2d((g_k, g_k))` where `g_k in {2, 4}` (`memory_key_grid_size`), flatten `[g_k * g_k * D]`, and L2-normalize to unit norm. Compute both stored keys (`E_xi` or frozen `P_rho(C_psi(o))`) and rollout queries `q_{t+k}` through the exact same `F.layer_norm -> AdaptiveAvgPool2d((g_k, g_k)) -> L2Norm` operator. Store keys and compact deltas in **`float32`** initially (`~17 MB` at `g_k=2` or `~42 MB` at `g_k=4` for `4,096` entries), and enforce `action_token` + `action_repeat` compatibility in retrieval. Define a validation-only `g_k in {2, 4}` selection protocol.
- **Why it resolves the problem:** Preserving spatial quadrants (`2x2`, `512`-d) or tile patches (`4x4`, `2048`-d) separates local changes (door vs wall, Crafter bottom HUD vs terrain), `LayerNorm` calibration aligns `z_t` and `z_hat_{t+k}` queries with stored keys, and `float32` eliminates `~3e-5` `float16` quantization noise on subtle `1e-4` action differences.
- **How it will be tested:** (1) Numeric separation test verifying that a MiniGrid state facing a closed door vs facing a wall with identical background has strictly lower `g_k=2/4` key similarity than duplicate frames and does not collide under deduplication; (2) query-key alignment test verifying normalized `E_xi` vs `z_t` retrieval consistency; (3) `g_k=2` vs `g_k=4` comparison on validation-only `static_toggle_h1`, `distinct_outcome_top1`, and batch latency.

### R3 — Causal and Data-Split Leakage Isolation (Siblings, Horizon `k`, Prefix Clones)
- **Original problem:** V1 only excluded `episode_key == cur_ep and step_id >= cur_step` (`§3.4`, `§6`), which fails on [`src/acwl/data/counterfactual.py`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/data/counterfactual.py) where `7` distinct `EpisodeKey`s share identical `starting_state_id`, identical `prefix_actions`, and identical `s_0`. In addition, checking `step_id >= t + k` at rollout step `k > 0` would leak steps `t..t+k-1` within the same episode.
- **Proposed solution:** Build an explicit composite eligibility mask `M_elig[b, l]` inside `MemoryRetriever` enforcing **all five guards simultaneously**: (1) `split_tag == "train"` (`EpisodeKey in allowed_train_keys`, zero validation/test data in training store); (2) matching `env_id`, `num_actions`, and `action_repeat`; (3) strict anchor temporal boundary `mem.episode_key != cur_ep or mem.step_id < anchor_step_t` (fixed at `anchor_step_t` across all horizons `k = 0..H-1`); (4) counterfactual sibling barrier `mem.starting_state_id is None or mem.starting_state_id != batch.starting_state_ids[b]`; and (5) exact frame-action transition clone barrier excluding `(obs_frame_id, action_token, next_obs_frame_id)` identical to the active query during training.
- **Why it resolves the problem:** Guarantees that neither sibling counterfactual branches sharing identical BFS prefixes/`s_0`, future steps inside the same trajectory, nor held-out validation/test episodes can ever leak into training or evaluation predictions.
- **How it will be tested:** Automated regression suite (`tests/test_m3_leakage.py`) asserting: (a) sibling branch `1` (`starting_state_id=S`) receives `0` retrieved hits from branches `0, 2..6` (`starting_state_id=S`) even when all `7` are indexed; (b) anchor `t` at rollout step `k=3` never retrieves `step_id >= t` from the same episode; (c) inserting a validation `EpisodeKey` into a `train`-scoped retriever raises `ValueError`; (d) online inference across sequential validation episodes never leaks episode `i` into `i+1` unless explicitly enabled under an online-eval protocol with reset between runs.

### R4 — Scope Decision on Working Memory vs. `TemporalContextModule`
- **Original problem:** V1 introduced `WorkingMemoryBuffer` (`W_max=64`) with an underspecified `Proj(pool(z_j), u_j)` summary `h_wm_t` duplicating [`TemporalContextModule`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/encoder.py#L206-L350) (`max_context_length=32`) and lacking any offline batched training pathway inside `M2SequenceBatch`.
- **Proposed solution:** Explicitly compare `TemporalContextModule` (`max_context_length = 32`) against episodic requirements and **defer `WorkingMemoryBuffer` from the first M3 implementation (`M3 Phase A`)**. Focus M3.1–M3.5 cleanly on **episodic memory (`EpisodicMemoryStore` + `MemoryConditionedBridge`)** while keeping `K <= 32` inside existing `TemporalContextModule`. Specify the exact `cached_prefix_latents` schema (`M3 Phase B`) required if longer-than-`32` causal working memory is justified later.
- **Why it resolves the problem:** Removes duplicate mechanism and dead-weight parameters, keeps the first M3 implementation testable on existing replay/counterfactual datasets (`K=4`), and avoids `16x` redundant CNN forward passes unless long-horizon experiments prove `K=32` insufficient.
- **How it will be tested:** Include `m2_long_context_K16` (using unmodified `WorldModel` with `context_length=16`) as an explicit control before ever activating `WorkingMemoryBuffer` in `Phase B`.

### R5 — Mathematical Retrieval Scoring, Validation-Only Calibration, and Unconfounded Ablations
- **Original problem:** V1 used an uncalibrated `sim_floor = 0.50` (broken under M2's `effective_rank = 2.68–4.33`), did not include `action_repeat` in scoring, allowed `tau_dedup` merging purely on `sim_state`, omitted a matched-capacity `zeroed_memory_bridge` control, lacked an `action_mismatch_retrieval` test, and left `max_similarity` unshuffled inside `retrieval_shuffled_control`.
- **Proposed solution:** Define explicit mathematical scoring combining `g_k`-spatial `sim_state`, discrete/embedding `sim_action`, exact `action_repeat` compatibility, and surprise adjustment `w_surp * tanh(S_mem)`; calibrate `sim_floor` solely from training/validation negative-pair quantile statistics (`val` negative-pair 95th percentile — never touched on held-out test states!); require **both** `sim_state >= tau_dedup` and outcome similarity `sim_outcome >= tau_outcome_dedup` before deduplicating; add **`zeroed_memory_bridge`** and **`action_mismatch_retrieval`**; and jointly shuffle `(outcome_deltas, weights, valid_mask, max_similarity, mean_surprise)` in `retrieval_shuffled_control`.
- **Why it resolves the problem:** Separates genuine retrieval signal from extra MLP capacity (`zeroed_memory_bridge`), proves action-specific conditioning (`action_mismatch_retrieval`), prevents confidence gating from leaking during shuffled controls, and stops different outcomes (`door_toggled` vs `no_change`) from merging in deduplication.
- **How it will be tested:** Controlled ablation benchmark checking `no_memory` vs `zeroed_memory_bridge` vs `episodic_surprise_prioritized` vs `retrieval_shuffled_control` vs `action_mismatch_retrieval`, plus unit tests proving `max_similarity` & `weights` permute identically with `outcome_deltas` under `retrieval_shuffled_control`.

---

## 1. Revised Architecture Diagram (`M3 Phase A` — Minimal Episodic Memory)

```mermaid
flowchart TB
    OBS["AgentObservation (o_t, a_prev, r_prev, step_id)"] --> BASE_CTX["M2 Online Backbone: E_phi -> C_psi -> P_rho -> z_t (B x N x D)"]
    OBS --> TARGET["M2 EMA Target: E_xi, no_grad -> z_target_t (B x N x D)"]

    BASE_CTX --> PRED["M2 Dynamics Step: F_theta(z_hat_(t+k), A_eta(a_(t+k))) -> z_hat_base"]
    ACT["M2 ActionEncoder: A_eta(a_(t+k)) -> u_(t+k) (B x D)"] --> PRED

    BASE_CTX -->|"k=0 pre-action z_hat = z_t"| QUERY["LayerNorm + Spatial Pool (g_k x g_k) + L2Norm -> q_(t+k) (B x g_k^2*D)"]
    NEXT -.->|"k>0 recursive pre-action z_hat"| QUERY
    QUERY --> RET["MemoryRetriever: Env/Split/Sibling/Step/Repeat Mask + Top-M Scoring"]
    ACT --> RET

    EM["EpisodicMemoryStore (Bounded float32 Store, C_ep <= 4096)"] <-->|"Top-M RetrievedMemoryBatch"| RET
    RET -->|"outcome_deltas, alpha_m, g_conf(max_sim)"| BRIDGE["MemoryConditionedBridge (CrossAttn + Zero-Init Gated Residual)"]
    PRED --> BRIDGE

    BRIDGE --> NEXT["z_hat_mem_(t+k+1) -> Loss Target & Recursive Next State"]
    NEXT -->|"post-step real o_(t+1)"| SURP["SurpriseScorer (Normalized Huber Error + Latent Delta)"]
    TARGET -->|"post-step z_target_(t+1)"| SURP
    SURP -->|"dedup-safe prioritized insert"| EM
```

---

## 2. Revised Component Responsibilities

1. **`WorldModel` (`src/acwl/models/world_model.py` — Unmodified):**
   Provides `E_phi`, `C_psi`, `P_rho`, `E_xi`, `A_eta`, `F_theta`. `MemoryAugmentedWorldModel` wraps `self.base_model = world_model` without altering any internal module or loss math.
2. **`SpatialMemoryProjector` (stateless helper in `src/acwl/memory/keys.py`):**
   Maps any `[B, N, D]` latent grid with `grid_shape = (H_feat, W_feat)` through:
   $$\text{SpatialKey}(z) = \text{L2Norm}\Big(\text{Flatten}\big(\text{AdaptiveAvgPool2d}_{g_k \times g_k}(\text{LayerNorm}_D(z))\big)\Big) \in \mathbb{R}^{B \times (g_k^2 \cdot D)}$$
   and produces compact outcome values `AdaptiveAvgPool2d((g_v, g_v))(LayerNorm_D(E_xi(o_{t+1})) - LayerNorm_D(E_xi(o_t)))` (`g_v = 2`, `N_mem = 4`) in **`float32`**.
3. **`EpisodicMemoryStore` (`src/acwl/memory/episodic.py`):**
   Bounded store (`C_ep = 4,096` max entries per `env_id`), pre-allocated contiguous `float32` tensor backing (`state_keys [C_ep, D_k]`, `outcome_deltas [C_ep, N_mem, D]`, `action_tokens [C_ep]`, `action_repeats [C_ep]`, metadata lists), strict `split_tag` enforcement, outcome-aware deduplication, and diversity-preserving priority eviction.
4. **`MemoryRetriever` (`src/acwl/memory/retriever.py`):**
   Applies hard eligibility masking (split, `env_id`, `num_actions`, `action_repeat`, causal `step_id < anchor_step_t`, `starting_state_id`, exact transition clone exclusion), executes mathematically specified similarity scoring (§7), and outputs `RetrievedMemoryBatch`.
5. **`MemoryConditionedBridge` (`src/acwl/models/memory_bridge.py`):**
   Zero-initialized gated cross-attention residual correcting `z_hat_base`:
   `CrossAttn(Q = LayerNorm(z_hat_base) [B, N, D], KV = Proj(outcome_deltas_weighted))` scaled by `tanh(alpha_mem) * sigmoid(w_g * max_sim + b_g)` (initialized `alpha_mem = 0.0`).
6. **`SurpriseScorer` (`src/acwl/memory/surprise.py`):**
   Post-step module computing normalized Huber prediction error, representation change `latent_delta_t`, and running standardized surprise per `env_id`.
7. **`M3ReplaySampler` & `M3Trainer` (`src/acwl/training/m3_dataset.py`, `src/acwl/training/m3_trainer.py`):**
   Produces `M3SequenceBatch`, forwards isolation metadata cleanly to `MemoryAugmentedWorldModel`, logs memory-specific diagnostics (`retrieval_hit_rate`, `gate_activation_mean`, `mean_top1_sim`, `static_toggle_h1`), and manages Mode-1 frozen-backbone vs Mode-2 fine-tune EMA & store refresh.

*(Deferred `M3 Phase B`: `WorkingMemoryBuffer` will only be added after `Phase A` if delayed-cue `K > 32` benchmarks show `TemporalContextModule(max_context_length=32)` is insufficient; if activated, `M3SequenceBatch` adds `cached_prefix_latents: float32 [B, W_max, D]` and `prefix_actions: int64 [B, W_max]` pre-encoded once per frozen encoder checkpoint.)*

---

## 3. Exact Data Schemas and Tensor Shapes

### 3.1 Training & Evaluation Batch (`M3SequenceBatch`)

| Field | Dtype & Shape | Semantics / Isolation Role |
|---|---|---|
| `context_obs` | `torch.uint8 [B, K, H_img, W_img, 3]` | Causal observations `[t-K+1 .. t]` |
| `context_actions` | `torch.int64 [B, max(K-1, 0)]` | Prior actions `[t-K+1 .. t-1]` |
| `context_mask` | `torch.bool [B, K]` | Left-padded `False` for `t < K-1`; `[:, -1]` always `True` |
| `rollout_actions` | `torch.int64 [B, H]` | Candidate/actual rollout actions `[t .. t+H-1]` |
| `action_repeats` | `torch.int64 [B, H]` | Action repeat duration (`>= 1`) per rollout step |
| `target_obs` | `torch.uint8 [B, H, H_img, W_img, 3]` | Future frames `[t+1 .. t+H]` (targets only; never queried by retriever!) |
| `valid_mask` | `torch.bool [B, H]` | Boundary mask (`terminated` / `truncated` / gap stops) |
| `terminated`, `truncated` | `torch.bool [B, H]` | Preserved distinct episode-end flags |
| `episode_keys` | `tuple[EpisodeKey, ...]` (`len = B`) | `(env_id, run_id, episode_id)` for same-episode causal masking |
| `step_ids` | `torch.int64 [B, H]` | `step_ids[:, 0]` = `anchor_step_t` (`-1` on padded tails) |
| `context_obs_frame_ids` | `tuple[tuple[str, ...], ...]` | Content-addressed frame IDs `[B, K]` (`""` on padded left) |
| `target_obs_frame_ids` | `tuple[tuple[str, ...], ...]` | Used strictly for clone-exclusion masking (`R3`) |
| `starting_state_ids` | `tuple[str \| None, ...]` (`len = B`) | Populated when backed by `counterfactual_index.json` (`None` otherwise) |
| `split_tag` | `str` (`"train"` \| `"val"` \| `"test"`) | Audited against `EpisodicMemoryStore.allowed_splits` |

### 3.2 Memory Records (`EpisodicMemoryRecord`, `RetrievedMemoryBatch`, `MemoryQueryMetadata`)

```python
@dataclass(frozen=True)
class EpisodicMemoryRecord:
    """Single episodic memory entry stored in float32 without PrivilegedDiagnostics."""
    memory_idx: int                      # Contiguous slot index in [0, C_ep)
    env_id: str
    split_tag: Literal["train", "online"]
    episode_key: EpisodeKey              # (env_id, run_id, episode_id)
    step_id: int                         # Step index inside episode_key
    starting_state_id: str | None        # Sibling counterfactual group ID (None for free rollouts)
    obs_frame_id: str                    # Content-addressed sha256_* for clone guard & lazy refresh
    next_obs_frame_id: str
    state_key: torch.Tensor              # float32 [D_k], L2Norm(Pool_{g_k}(LayerNorm(E_xi(o_t))))
    action_token: int                    # int in [0, ActionSpaceSpec.n)
    action_repeat: int                   # int >= 1
    outcome_delta_compact: torch.Tensor  # float32 [N_mem, D], Pool_{2x2}(LN(E_xi(o_{t+1})) - LN(E_xi(o_t)))
    outcome_delta_key: torch.Tensor      # float32 [N_mem * D], L2Norm(flatten(outcome_delta_compact)) for dedup check
    reward: float
    terminated: bool
    truncated: bool
    pred_error: float
    surprise: float
    salience: float
    encoder_step: int                    # EMA step of E_xi at encoding time
    hit_count: int = 0
    last_used_step: int = 0

@dataclass(frozen=True)
class RetrievedMemoryBatch:
    """Retrieved Top-M conditioning payload for step k of a rollout."""
    outcome_deltas: torch.Tensor         # float32 [B, M, N_mem, D]
    weights: torch.Tensor                # float32 [B, M], softmax weights (0 where ~valid_mask)
    valid_mask: torch.Tensor             # bool [B, M]
    max_similarity: torch.Tensor         # float32 [B], 0.0 when no valid hit passes sim_floor
    mean_surprise: torch.Tensor          # float32 [B], 0.0 when no valid hit
    retrieved_indices: torch.Tensor      # int64 [B, M], -1 on invalid slots (hit-count & audit only)
```

**RAM & Speed Budget (`C_ep = 4,096`, `D = 128`, `N_mem = 4`, `float32`):**
- At `g_k = 2` (`D_k = 512`): keys = `8.39 MB`, deltas = `8.39 MB`, delta keys = `8.39 MB` -> **`~25.2 MB` total**, vectorized search `< 0.5 ms/batch`.
- At `g_k = 4` (`D_k = 2048`): keys = `33.55 MB`, deltas = `8.39 MB`, delta keys = `8.39 MB` -> **`~50.3 MB` total**, vectorized search `< 1.5 ms/batch`.

---

## 4. M2 Integration and Checkpoint-Loading Contract

### 4.1 `MemoryAugmentedWorldModel` Delegation Interface
`MemoryAugmentedWorldModel(nn.Module)` exposes the full contract inspected by `M3Trainer`, `ema.py`, `metrics.py`, and `checkpoint.py`:
- Submodules: `self.base_model: WorldModel` (M2 untouched) + `self.bridge: MemoryConditionedBridge` (zero-init gated cross-attention + residual MLP).
- Delegated attributes & methods:
  - `@property target_encoder -> self.base_model.target_encoder`
  - `@property action_encoder -> self.base_model.action_encoder`
  - `train(mode=True)`: calls `super().train(mode)` and forces `self.base_model.target_encoder.eval()` with `requires_grad_(False)` (plus freezes `base_model.online_encoder`, `context_module`, `action_encoder`, `predictor` in eval/no-grad when `freeze_base_model=True`).
  - `online_parameters()`: returns `[p for p in self.bridge.parameters() if p.requires_grad]` in **Mode 1 (`freeze_base_model=True`)**, or `self.base_model.online_parameters() + list(self.bridge.parameters())` in **Mode 2 (`freeze_base_model=False`)**.
  - `ema_update(decay)`: returns `0.0` (no-op) when `freeze_base_model=True`; delegates to `self.base_model.ema_update(decay)` in Mode 2.

### 4.2 Loading Pretrained M2 Checkpoints (`load_m2_backbone`) and Saving M3 Checkpoints
Because [`checkpoint.py:125-133`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/checkpoint.py#L125-L133) requires exact `world_model.state_dict()` key matching:
1. **`load_m2_backbone(m2_ckpt_path, m3_model, map_location="cpu")`:** Calls existing [`load_checkpoint(m2_ckpt_path, world_model=m3_model.base_model, optimizer=None, restore_rng=False)`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/checkpoint.py#L168-L238) directly on `m3_model.base_model`! Zero changes to `checkpoint.py`, preserves full validation of `base_model` shapes/keys, and keeps `bridge` zero-initialized (`alpha_mem = 0.0`).
2. **Full M3 checkpointing:** [`save_checkpoint`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/checkpoint.py#L53-L116) and [`load_checkpoint`](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/checkpoint.py#L168-L238) operate directly on `world_model=m3_model` (storing/restoring both `base_model.*` and `bridge.*`, optimizer state, RNG state, and `extra={"memory_store_fingerprint": store.fingerprint(), "m2_backbone_ckpt": ...}`). Because `m3_model.target_encoder` delegates to `base_model.target_encoder`, `load_checkpoint` lines `219-222` automatically keep `target_encoder` frozen and `.eval()`.
3. **Episodic store persistence:** `EpisodicMemoryStore` persists atomically (`temp + fsync + os.replace`) alongside checkpoints in `memory/episodic_store.pt` (never serialized inside `torch.optim` state).

### 4.3 Step-`k` Rollout Conditioning & Equivalence Guarantee
For rollout `k = 0 .. H-1` starting from `z_hat = z_t = self.base_model.encode_context(...)`:
1. Compute calibrated spatial query on the **pre-action state** $\hat{z}$ entering action $a_{t+k}$ (matching `(state_key(o_t), a_t) -> outcome_delta` semantics):
   $$q_{t+k} = \text{SpatialKey}(\hat{z}) \in \mathbb{R}^{B \times (g_k^2 \cdot D)}$$
2. Retrieve `R_{t+k} = retriever.query_step(q_{t+k}, rollout_actions[:, k], action_repeats[:, k], action_embeds[:, k], query_meta, k_step=k)`.
3. Compute base M2 transition: `z_hat_base = self.base_model.predictor.step(z_hat, action_embeds[:, k], grid_shape=grid_shape)`.
4. Compute bridge output (strictly masked where `~R.valid_mask.any(dim=-1)`):
   $$\Delta_{\text{mem}} = \tanh(\alpha_{\text{mem}}) \cdot g_{\text{conf}}(R.\text{max\_similarity}) \cdot \text{CrossAttnResidual}(\text{LayerNorm}(\hat{z}^{\text{base}}), R)$$
   $$\hat{z}^{\text{mem}}_{t+k+1} = \hat{z}^{\text{base}} + \Delta_{\text{mem}}$$
5. When `alpha_mem == 0.0` (step `0` before training) or `R.valid_mask.sum() == 0` (empty/ablation memory), `tanh(0.0) = 0.0` and invalid slots are zero-masked -> `z_hat_mem` equals `z_hat_base` bit-for-bit (`max_abs_diff == 0.0`).

---

## 5. Memory Insertion and Retrieval Algorithms

### 5.1 Outcome-Aware Post-Step Insertion & Deduplication (`EpisodicMemoryStore`)
Executed strictly **after** real transition `(o_t, a_t) -> (o_{t+1}, r_t, term_t, trunc_t)` is observed:
1. Encode `state_key = SpatialKey(E_xi(o_t))` and `outcome_delta_compact = Pool_{2x2}(LayerNorm(E_xi(o_{t+1})) - LayerNorm(E_xi(o_t)))`, plus `outcome_delta_key = L2Norm(flatten(outcome_delta_compact))` in `float32`.
2. Compute `pred_error_t`, `latent_delta_t`, and `surprise_t` via `SurpriseScorer`.
3. Find best matching existing entry `(s*, a_t, rep_t)` matching `env_id`, `action_token == a_t`, and `action_repeat == rep_t`:
   - **Precondition-safe deduplication (`R2`):** Merge in-place **ONLY IF** `cos(state_key, s*.state_key) >= tau_dedup` (e.g., `0.97`) **AND** `cos(outcome_delta_key, s*.outcome_delta_key) >= tau_outcome_dedup` (e.g., `0.95`)!
   - If the state key is close (`>= 0.97`) **but the outcome differs (`< 0.95`, e.g., `door_toggled` vs `no_change`)**, do **NOT** merge — insert as a distinct record (and decrease local merge threshold so both outcomes coexist cleanly!).
4. Otherwise insert if utilization `< 0.50 * C_ep`, `surprise_t >= tau_insert`, `r_t != 0.0`, `terminated_t`, or max state similarity `< tau_dedup`.
5. **Eviction at `len == C_ep`:** Reserve `25%` diversity slots (`lowest max-redundancy` across state-action space); evict lowest `prio_i = w_s * surprise_i + w_u * log(1 + hit_count_i) + w_rew * (|r_i| > 0 or term_i) - w_lru * age_norm_i` from remaining `75%`.

### 5.2 Mathematical Retrieval Scoring Specification (`R5`)
For query item `b` at rollout step `k`, query key $q_b \in \mathbb{R}^{D_k}$, action token $a_b$, action repeat $r_b$, action embedding $u_b \in \mathbb{R}^D$, and stored entries $i \in \{0 \dots L-1\}$:

1. **Eligibility Mask $E_{b, i} \in \{\text{True}, \text{False}\}$** (enforcing R3 invariants — see §6).
2. **State Similarity:**
   $$s^{\text{state}}_{b, i} = q_b^\top K_{\text{mem}, i} \in [-1, 1]$$
3. **Action & Repeat Relevance:**
   $$s^{\text{act}}_{b, i} = \mathbb{I}[r_{\text{mem}, i} == r_b] \cdot \Big(\lambda_{\text{exact}} \mathbb{I}[a_{\text{mem}, i} == a_b] + (1 - \lambda_{\text{exact}})\cos(A_\eta(a_{\text{mem}, i}), u_b)\Big)$$
   where `action_repeat` mismatch is also hard-excluded in `E_{b, i}` (`r_mem == r_b`).
4. **Thresholded Relevance & Tie-Breaking Score:**
   Let $\tilde{E}_{b, i} = E_{b, i} \land (s^{\text{state}}_{b, i} \ge \tau_{\text{sim}}) \land (a_{\text{mem}, i} == a_b \text{ or } \neg\text{require\_exact\_action})$.
   For eligible entries ($\tilde{E}_{b, i} = \text{True}$):
   $$\text{score}_{b, i} = w_{\text{state}} s^{\text{state}}_{b, i} + w_{\text{act}} s^{\text{act}}_{b, i} + w_{\text{surp}} \tanh(S_{\text{mem}, i}) - w_{\text{rec}} \text{age\_norm}_i$$
   and $-\infty$ where $\neg \tilde{E}_{b, i}$.
5. **Top-`M` Selection & Confidence Gating:**
   - Take Top-$M$ entries ($M = 4$ default) sorted by $\text{score}_{b, \cdot}$.
   - Set `valid_mask[b, m] = True` iff slot $m$ score is finite ($\tilde{E}_{b, i_m}$ holds).
   - Compute attention weights $\alpha_{b, \cdot} = \text{softmax}(\text{score}_{b, \text{top}M} / T)$ over valid slots, strictly `0.0` where all $M$ slots are invalid (`~valid_mask.any()`).
   - `max_similarity[b]` = $\max_{m: \text{valid}} s^{\text{state}}_{b, i_m}$ (`0.0` if no valid slots).

### 5.3 Validation-Only Calibration of `sim_floor` ($\tau_{\text{sim}}$) & Key Grid Selection ($g_k$) (`R2`, `R5`)
- Populate `EpisodicMemoryStore` strictly from `train_keys`.
- Using **validation split queries only** (never held-out final test sets):
  1. Compute empirical distribution of $s^{\text{state}}$ for matched-outcome pairs (`same semantic outcome bucket` or `same action + non-zero dynamic vs static match`) vs unrelated/wrong-precondition pairs (`different semantic outcome`).
  2. Set $\tau_{\text{sim}}$ to maximize F1 separation between matching-precondition hits and mismatched-precondition false positives (or fixed percentile of negative cross-state similarity on `train`/`val`, e.g., `p90` of negative pairs), and **freeze $\tau_{\text{sim}}$ and $g_k \in \{2, 4\}$ before any final test evaluation**.

---

## 6. Causal and Data-Split Isolation Rules (`R3`)

During every retrieval call (`MemoryRetriever.query_step`), slot $i$ is eligible for query $b$ **if and only if ALL hold**:

1. **Split Quarantine:** `mem.split_tag == "train"` (or during online eval, explicit read-only frozen `"train"` store optionally plus current active episode `"online"` entries strictly prior to `anchor_step_t`). **Validation (`"val"`) and held-out test (`"test"`) episodes never enter the training memory store.**
2. **Environment & Repeat Guard:** `mem.env_id == query.env_id` and `mem.action_repeat == query.action_repeat`.
3. **Anchor-Locked Temporal Boundary:**
   $$\neg\big(\text{mem.episode\_key} == \text{query.episode\_key} \;\land\; \text{mem.step\_id} \ge \text{query.anchor\_step\_t}\big)$$
   Anchored strictly at `anchor_step_t` (not `anchor_step_t + k`) across all rollout horizons $k = 0 \dots H-1$.
4. **Counterfactual Sibling Barrier:**
   If `query.starting_state_ids[b]` is not `None`, require:
   $$\text{mem.starting\_state\_id} \ne \text{query.starting\_state\_ids[b]}$$
   Blocking all $7$ sibling branches spawned from identical `prefix_actions` and `s_0`.
5. **Exact Transition Clone Guard (Training Only):**
   During `training` mode, exclude any stored entry whose `(obs_frame_id, action_token, next_obs_frame_id)` equals the active step `k`'s `(query_frame_id[b, k], query_action[b, k], target_frame_id[b, k])`, preventing identical frame-action cloning even across distinct random trajectories.

---

## 7. Revised Experiments and Ablations (`M3 Phase A`)

All ablations run on the exact [`M2_CONTROLLED_ACTION_EVALUATION.md`](file:///Users/harshitatolani/Sahil/ml/jepa/M2_CONTROLLED_ACTION_EVALUATION.md) split (`80` train / `20` held-out `starting_state_id`s, `4,828` train / `1,178` val windows + `140` counterfactual `s_0` probes), `3+` random seeds (`42, 43, 44`), identical M2 hyperparameters (`channels=(32,64,128,128)`, `D=128`, `H=4`, `lr=3e-4`, `M2Trainer` Huber objective), and **zero test-set tuning**:

| Condition / Ablation | Trainable Params | Memory Inputs Active? | Scientific Hypothesis Isolated |
|---|---|---|---|
| 1. `no_memory` (M2 baseline) | Frozen M2 (`0` bridge) | No | Reference M2 performance (`0.007145` val, `0.006344` dynamic cf, `0.0185` `toggle`) |
| 2. **`zeroed_memory_bridge`** *(New, R5)* | `bridge` (`~80K`) | **Zeroed** (`outcome_deltas=0`, `valid=False`) | Controls strictly for extra trainable bridge MLP capacity over frozen `F_theta` |
| 3. `episodic_uniform_no_surprise` | `bridge` | Yes (FIFO/uniform, `w_surp=0`) | Baseline retrieval value without surprise prioritization |
| 4. `episodic_surprise_prioritized` | `bridge` | Yes (`w_surp > 0`, outcome-aware dedup) | Tests whether surprise storage + prioritization outperforms uniform FIFO |
| 5. **`retrieval_shuffled_control`** *(Fixed, R5)* | Frozen trained #4 | **Jointly permuted** `(deltas, weights, valid_mask, max_sim, surprise)` | Proves predictions depend on *matched* memories rather than constant bridge/gate statistics |
| 6. **`action_mismatch_retrieval`** *(New, R5)* | Frozen trained #4 | Same-state memories for wrong action `b != a` | Proves retrieved memories encode action-specific outcomes `(s, a -> o')` |
| 7. **`m2_long_context_K16`** *(R4)* | Full M2 (`K=16`) | No (`TemporalContextModule` only) | Establishes short-horizon temporal context baseline before ever building `WorkingMemoryBuffer` |

**Primary Evaluation Metrics:**
- Overall `val_loss` & per-horizon `h1..h4`
- `static_toggle_h1` (`17/20` non-door states vs `3/20` door states) and `h1_dynamic` / `h1_static`
- Counterfactual `pairwise_dyn_dyn`, `distinct_outcome_top1`, `MRR`
- **Retrieval quality diagnostics:** `retrieval_hit_rate`, `mean_top1_sim`, `outcome_cosine_accuracy` (`cos(retrieved_delta, true_delta)`), `gate_activation_mean`, `delta_from_zeroed_bridge`, and retrieval overhead (`ms/step`).

---

## 8. M3.1–M3.5 Implementation Sequence

1. **M3.1 — Spatial Keys, `SurpriseScorer`, & Isolation-Enforced `EpisodicMemoryStore` (`R2`, `R3`):**
   Implement `src/acwl/memory/{keys,surprise,episodic,retriever}.py`, `float32` `[2x2]` / `[4x4]` spatial keys, outcome-aware deduplication, `starting_state_id` + `step_id < anchor_step_t` + `action_repeat` + split guards, and atomic persistence.
   *Gate:* `tests/test_m3_memory_store.py` and `tests/test_m3_leakage.py` passing (`0` sibling/future/val leaks).
2. **M3.2 — `MemoryConditionedBridge`, `MemoryAugmentedWorldModel`, & `load_m2_backbone` (`R1`, `R2`):**
   Implement `src/acwl/models/memory_bridge.py` & `memory_world_model.py` with zero-init gates and `world_model.py` delegation.
   *Gate:* `max_abs_diff == 0.0` vs M2 `WorldModel`, target isolation (`requires_grad=False`, `grad=None`), checkpoint round-trip parity, MPS `_accum_dtype` compatibility.
3. **M3.3 — `M3SequenceBatch`, `M3ReplaySampler`, & `M3Trainer` (`R1`, `R3`, `R5`):**
   Implement `src/acwl/training/m3_dataset.py` & `m3_trainer.py`, validation-only `sim_floor` + `g_k in {2, 4}` selection script, and `retrieval_shuffled_control` / `zeroed_memory_bridge` hooks.
   *Gate:* `M3Trainer` training step, `.eval()` immutability, zero-leakage batch integration test.
4. **M3.4 — Controlled `MiniGrid` `Phase A` Multi-Seed Ablation Experiment (`R5`):**
   Execute all 7 conditions across seeds `[42, 43, 44]` on `MiniGrid-DoorKey-5x5-v0` counterfactual dataset + `60`-episode random dataset, reporting honest `delta_from_zeroed_bridge` and `static_toggle_h1`.
5. **M3.5 (Conditional `Phase B`) — `WorkingMemoryBuffer` vs `m2_long_context_K16` (`R4`):**
   Proceed to `WorkingMemoryBuffer` (`cached_prefix_latents`) **only** if a delayed-cue task (`lag > 32`) is added and `m2_long_context_K16/32` cannot solve it; verify cross-environment shape compatibility on `64x64x3` / `17`-action synthetic Crafter-contract inputs.

---

## 9. Risks, Limitations, and Acceptance Criteria

- **Key Risks & Mitigations:**
  - *Collapsed M2 encoder rank (`effective_rank = 2.68–4.33`):* Spatial `g_k=2/4` keys preserve spatial contrast even when per-token rank is low; if `2x2` remains insufficient in `M3.3`, Mode-2 cautious unfreezing of `C_psi`/`F_theta` is tested as an explicit ablation.
  - *Bridge capacity confound:* Guarded directly by `zeroed_memory_bridge`.
  - *Future Crafter/Atari shift:* `g_k=4` naturally isolates Crafter's bottom HUD row (`4x4` native grid), `action_repeat` filtering prevents frame-skip aliasing, and Mode-2 key refresh keeps `target_encoder` aligned. Note explicitly that Atari velocity cues with `g_k` built from `E_xi(o_t)` remain single-frame unless `key_source="context_z"` (`P_rho(C_psi)`) is selected via `R2`.
- **M3 Acceptance Criteria:**
  1. All existing M0/M1/M2 tests (`91+`) and new M3 leakage/integration/parity tests pass with `-W error`.
  2. `episodic_surprise_prioritized` beats **both** `no_memory` and **`zeroed_memory_bridge`** on held-out `val_loss` and/or `static_toggle_h1` / counterfactual `distinct_outcome_top1` across `>= 3` seeds, and degrades strictly under **`retrieval_shuffled_control`** and **`action_mismatch_retrieval`**.
  3. Zero `starting_state_id`, future `step_id`, or `val`/`test` episode leakage passes verified adversarial tests.
