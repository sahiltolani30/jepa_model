# ACWL M3 — Memory Architecture Design V3.1 (Final Interface Freeze)

**Status:** Final Interface Freeze Before Implementation  
**Branch:** `feat/m2-core-world-model`  
**Frozen M2 Baseline Commit:** `a320131ded760e7e8acb00c64143fc334bb8e192`  
**Supersedes Interface & Retrieval Ambiguities In:** [M3_MEMORY_ARCHITECTURE_DESIGN_V3.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_MEMORY_ARCHITECTURE_DESIGN_V3.md), [M3_MEMORY_ARCHITECTURE_DESIGN_V2.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_MEMORY_ARCHITECTURE_DESIGN_V2.md)

---

## Executive Summary of V3.1 Corrections

This V3.1 document freezes every M3 Phase A Python interface, dtype, shape, gradient, error, and safety contract before source code creation begins:

1. **Complete Interface Contracts (§1):** Specifies exact Python signatures, tensor shapes, dtypes, device rules, return types, gradient isolation, and validation errors for all 11 M3 dataclasses, store APIs, modules, sampler, and trainer methods, including full R3 metadata (`split_tag`, `episode_keys`, `step_ids` / `anchor_steps`, `starting_state_ids`, `context_obs_frame_ids`, `target_obs_frame_ids`).
2. **Dangling Cross-Reference Fix (§1.7):** [M3_MEMORY_ARCHITECTURE_DESIGN_V3.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_MEMORY_ARCHITECTURE_DESIGN_V3.md#L190) (Section 6, `M3.3` table row) cited `M3SequenceBatch (full §3.1 contract)`, which referred erroneously to V2 §3.1 while V3 §3.1 defines *M3 Phase A Strict Mode-1 Contract*. **Section 1.7 below is now the single authoritative specification of `M3SequenceBatch`.**
3. **Phase A Retrieval Scope Lock (`k = 0` Only, §2):** Freezes `M3 Phase A` exclusively to `k = 0` retrieval (`o_t = context_obs[:, -1]` encoded by frozen $E_\xi$), deferring `k >= 1` rollout re-querying (`q_{t+k}`) behind explicit quantitative alignment and improvement gates.
4. **Robust `safe_masked_softmax` Specification (§3):** Fixes four subtle edge cases in V3 §2.1 (hardcoded `-1e9` literal, assumed `dim=-1` in `zeros_like(logits[..., :1])`, unvalidated non-finite valid logits, and `shape[dim] == 0` reduction crashes) and explicitly bans PyTorch's `nn.MultiheadAttention(key_padding_mask=...)` on sparse/all-masked rows.
5. **Zero-Delta Static Dedup Fix (§1.3):** Explicitly defines cosine equivalence for identical zero-magnitude outcomes (`||Δz_i|| <= 1e-6` vs `||Δz_j|| <= 1e-6 -> 1.0`) so blocked wall/no-change transitions still deduplicate safely while `changed vs static` remain strictly separated (`0.0`).
6. **Testable Acceptance Criteria (§4):** Establishes quantitative pass/fail gates without claiming any M3 test as executed prior to implementation.

---

## 1. Frozen Python Interfaces & Schemas

**Common Validation Conventions (matching M2 `src/acwl/`):**
- All integer arguments reject `bool` / `np.bool_` (`TypeError`) and enforce bounds (`ValueError`).
- All scalar float arguments reject `bool`, `np.bool_`, `complex`, and `np.complexfloating` (`TypeError`), and reject `NaN`/`±Inf` (`ValueError`).
- `EpisodeKey` is `tuple[str, str, int]` (`(env_id, run_id, episode_id)` from `acwl.data.storage`).
- `_accum_dtype(device)` uses `torch.float32` on `mps` and `torch.float64` elsewhere (matching `src/acwl/models/world_model.py:29-31`).

---

### 1.1 `EpisodicMemoryRecord` (`src/acwl/memory/episodic.py`)

```python
@dataclass(frozen=True)
class EpisodicMemoryRecord:
    """Immutable single episodic transition experience stored strictly in float32."""

    memory_idx: int
    env_id: str
    split_tag: Literal["train", "online"]
    episode_key: EpisodeKey
    step_id: int
    starting_state_id: str | None
    obs_frame_id: str
    next_obs_frame_id: str
    state_key: torch.Tensor              # float32 [D_k], D_k = g_k^2 * D
    action_token: int
    action_repeat: int
    outcome_delta_compact: torch.Tensor  # float32 [N_mem, D], N_mem = 4 (2x2 pool)
    outcome_delta_key: torch.Tensor      # float32 [N_mem * D]
    reward: float
    terminated: bool
    truncated: bool
    pred_error: float
    surprise: float
    salience: float
    encoder_step: int
    hit_count: int = 0
    last_used_step: int = 0
```

- **Required arguments:** All fields except `hit_count` and `last_used_step`.
- **Optional arguments:** `starting_state_id: str | None` (may be `None` for non-counterfactual rollouts), `hit_count: int = 0`, `last_used_step: int = 0`.
- **Tensor shapes & dtypes:**
  - `state_key`: `torch.float32`, rank-1 `[D_k]` (`D_k > 0`, unit L2 norm `| ||state_key||_2 - 1.0 | <= 1e-4`).
  - `outcome_delta_compact`: `torch.float32`, rank-2 `[N_mem, D]` (`N_mem >= 1`, `D >= 1`, Phase A default `N_mem = 4`, `D = 128`).
  - `outcome_delta_key`: `torch.float32`, rank-1 `[N_mem * D]`, unit L2 norm `| ||k||_2 - 1.0 | <= 1e-4` OR exact zero vector (`||k||_2 <= 1e-6`) when `||outcome_delta_compact||_2 <= 1e-6`.
- **Device requirement:** Both `state_key`, `outcome_delta_compact`, and `outcome_delta_key` must share the same device (CPU for canonical persistence; CPU or MPS when materialized in memory).
- **Return value:** Immutable frozen dataclass instance.
- **Gradient behavior:** All tensors must have `requires_grad == False` and `grad_fn is None` (`.detach()` clones stored).
- **Validation & errors:**
  - `TypeError`: `bool` passed for `int`/`float` fields; non-`bool` for `terminated`/`truncated`; wrong tensor dtypes (`!= torch.float32`); non-tuple or malformed `episode_key`.
  - `ValueError`: empty strings (`env_id`, `obs_frame_id`, `next_obs_frame_id`, empty non-`None` `starting_state_id`, empty `episode_key[1]`); `split_tag not in ("train", "online")` (explicitly rejects `"val"` and `"test"`); `episode_key[0] != env_id`; `memory_idx < 0`, `step_id < 0`, `episode_key[2] < 0`, `action_token < 0`, `action_repeat < 1`, `encoder_step < 0`, `hit_count < 0`, `last_used_step < 0`; `pred_error < 0` or `salience < 0`; non-finite float or tensor entries; `requires_grad == True`; mismatched tensor device or shape (`outcome_delta_key.numel() != outcome_delta_compact.numel()`).

---

### 1.2 `RetrievedMemoryBatch` (`src/acwl/memory/retriever.py`)

```python
@dataclass(frozen=True)
class RetrievedMemoryBatch:
    """Conditioning payload returned by MemoryRetriever.query_step for one step k."""

    outcome_deltas: torch.Tensor     # float32 [B, M, N_mem, D]
    weights: torch.Tensor            # float32 [B, M]
    valid_mask: torch.Tensor         # bool    [B, M]
    max_similarity: torch.Tensor     # float32 [B]
    mean_surprise: torch.Tensor      # float32 [B]
    retrieved_indices: torch.Tensor  # int64   [B, M]

    @classmethod
    def empty(
        cls,
        batch_size: int,
        top_m: int,
        num_mem_tokens: int,
        latent_dim: int,
        *,
        device: torch.device | str = "cpu",
    ) -> RetrievedMemoryBatch: ...

    def to(self, device: torch.device | str) -> RetrievedMemoryBatch: ...
```

- **Required arguments:** All 6 tensor fields (or `batch_size, top_m, num_mem_tokens, latent_dim` for `.empty()`).
- **Optional arguments:** `device: torch.device | str = "cpu"` in `.empty()`.
- **Tensor shapes & dtypes:**
  - `outcome_deltas`: `torch.float32`, `[B, M, N_mem, D]` (`B >= 1, M >= 1, N_mem >= 1, D >= 1`; `0.0` on invalid slots).
  - `weights`: `torch.float32`, `[B, M]` (`>= 0.0`; `0.0` on `~valid_mask`; rows with `valid_mask[b].any()` sum to `1.0 +- 1e-4`; all-invalid rows are exact `0.0`).
  - `valid_mask`: `torch.bool`, `[B, M]`.
  - `max_similarity`: `torch.float32`, `[B]` (exact `0.0` where `~valid_mask[b].any()`, otherwise in `[-1.0 - 1e-5, 1.0 + 1e-5]`).
  - `mean_surprise`: `torch.float32`, `[B]` (exact `0.0` where `~valid_mask[b].any()`, finite).
  - `retrieved_indices`: `torch.int64`, `[B, M]` (`>= 0` where `valid_mask`, exact `-1` where `~valid_mask`; strictly for hit-count updates and audit, never consumed by `MemoryConditionedBridge`).
- **Device requirement:** All 6 tensors must reside on the exact same `torch.device` (`cpu` or `mps`).
- **Return value:** Immutable frozen dataclass instance (`.to(device)` returns a new `RetrievedMemoryBatch`).
- **Gradient behavior:** Non-differentiable data carrier (`requires_grad == False` for every field).
- **Validation & errors:**
  - `TypeError`: wrong tensor type/dtype (e.g., `float16` deltas or non-bool `valid_mask`).
  - `ValueError`: shape mismatch across batch/slot dims `[B, M]`; non-finite values; negative weights; weight sum mismatch on valid rows; non-zero `max_similarity` or `mean_surprise` on all-invalid rows; inconsistent `retrieved_indices < 0` on `valid_mask=True` or `!= -1` on `valid_mask=False`; device mismatch across fields.

---

### 1.3 `EpisodicMemoryStore.add()` (`src/acwl/memory/episodic.py`)

**Constructor contract:**
```python
class EpisodicMemoryStore:
    def __init__(
        self,
        *,
        capacity: int = 4096,
        latent_dim: int = 128,
        key_grid_size: Literal[2, 4] = 2,
        value_grid_size: int = 2,
        num_actions: int = 7,
        allowed_splits: tuple[Literal["train", "online"], ...] = ("train",),
        tau_dedup: float = 0.97,
        tau_outcome_dedup: float = 0.95,
        tau_insert: float = 0.0,
        diversity_fraction: float = 0.25,
        eviction_weights: tuple[float, float, float, float] = (1.0, 0.25, 0.5, 0.2),
        seed: int = 0,
        device: torch.device | str = "cpu",
    ) -> None: ...
```

**`add()` contract:**
```python
def add(
    self,
    *,
    env_id: str,
    split_tag: Literal["train", "online"],
    episode_key: EpisodeKey,
    step_id: int,
    starting_state_id: str | None,
    obs_frame_id: str,
    next_obs_frame_id: str,
    state_key: torch.Tensor,              # float32 [D_k]
    action_token: int,
    action_repeat: int,
    outcome_delta_compact: torch.Tensor,  # float32 [N_mem, D]
    reward: float,
    terminated: bool,
    truncated: bool,
    pred_error: float,
    surprise: float,
    salience: float,
    encoder_step: int,
    current_step: int = 0,
    force_insert: bool = False,
) -> Literal["inserted", "merged", "skipped_low_priority"]:
```

- **Required arguments:** All keyword-only arguments above except `current_step` and `force_insert`.
- **Optional arguments:** `starting_state_id: str | None` (`None` permitted), `current_step: int = 0`, `force_insert: bool = False`.
- **Tensor shapes & dtypes:**
  - `state_key`: `torch.float32`, `[D_k]` where `D_k = key_grid_size ** 2 * latent_dim` (`512` for `g_k=2`, `2048` for `g_k=4`).
  - `outcome_delta_compact`: `torch.float32`, `[N_mem, D]` where `N_mem = value_grid_size ** 2` (`4`) and `D = latent_dim` (`128`).
- **Device requirement:** Input tensors on any compatible device (`cpu` or `mps`) are detached and transferred to `self.device` internally inside `torch.no_grad()`. Store backing tensors (`state_keys [C_ep, D_k]`, `outcome_deltas [C_ep, N_mem, D]`, `outcome_delta_keys [C_ep, N_mem * D]`, scalar buffers) stay in `torch.float32` (`outcome_delta_keys` kept on CPU for MPS memory savings if `self.device.type == "mps"`).
- **Return value:**
  - `"merged"` if an existing matching entry `(env_id, action_token, action_repeat)` satisfies `cos(state_key, existing.state_key) >= tau_dedup` **AND** `outcome_similarity(new_delta_key, existing_delta_key) >= tau_outcome_dedup` (updates priority metadata / running EMA delta safely).
  - `"inserted"` if inserted into a free slot or after evicting a lower-priority non-diversity-reserved slot when at capacity.
  - `"skipped_low_priority"` if store is above half capacity and admission gate fails (`surprise < tau_insert and reward == 0.0 and not terminated and max_state_sim >= tau_dedup` with `force_insert=False`) OR capacity eviction rejects a lower-priority incoming record.
- **Outcome similarity corner case (Zero-Delta Static Transitions):**
  $$\text{outcome\_sim}(u, v) = \begin{cases} 1.0 & \text{if } \|u\|_2 \le 10^{-6} \text{ and } \|v\|_2 \le 10^{-6} \\ 0.0 & \text{if exactly one norm } \le 10^{-6} \\ u^\top v & \text{otherwise (both unit L2-normalized)} \end{cases}$$
  This ensures blocked wall-bumping transitions (`o_{t+1} == o_t`, zero delta) merge with other identical blocked outcomes while never merging with visually changing transitions (`door_toggled`).
- **Gradient behavior:** Executed strictly inside `with torch.no_grad():`; input tensors are `.detach()`ed and never attach graph nodes to store buffers.
- **Validation & errors:**
  - `ValueError`: `split_tag not in self.allowed_splits` (guarantees `"val"`/`"test"` cannot be inserted into a `"train"` store); `episode_key[0] != env_id`; `action_token < 0 or action_token >= self.num_actions`; `action_repeat < 1`; duplicate `(episode_key, step_id)` already stored; non-finite tensors/scalars; wrong `state_key`/`outcome_delta_compact` shapes; non-unit `state_key` (`|norm - 1| > 1e-3`).
  - `TypeError`: wrong arg types, `bool` for numeric fields, non-`float32` tensor dtypes, non-`bool` flags.

---

### 1.4 `EpisodicMemoryStore.save()` and `EpisodicMemoryStore.load()` (`src/acwl/memory/episodic.py`)

```python
def save(
    self,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path: ...

@classmethod
def load(
    cls,
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    allowed_splits: tuple[Literal["train", "online"], ...] | None = None,
) -> EpisodicMemoryStore: ...

def fingerprint(self) -> str: ...
```

- **Required arguments:**
  - `save(path)`: target file path (e.g., `<run_dir>/memory/episodic_store.pt`).
  - `load(path)`: existing store artifact path.
- **Optional arguments:**
  - `save`: `overwrite: bool = False`.
  - `load`: `map_location: str | torch.device = "cpu"`, `allowed_splits: tuple[Literal["train", "online"], ...] | None = None` (defaults to persisted `config["allowed_splits"]` after rejecting `"val"`/`"test"`).
- **Tensor shapes & dtypes (persisted on CPU):**
  - `state_keys`: `float32 [size, D_k]`
  - `outcome_deltas`: `float32 [size, N_mem, D]`
  - `outcome_delta_keys`: `float32 [size, N_mem * D]`
  - `action_tokens`, `action_repeats`, `step_ids`, `encoder_step`, `hit_count`, `last_used_step`: `int64 [size]`
  - `rewards`, `pred_error`, `surprise`, `salience`: `float32 [size]`
  - `terminated`, `truncated`: `bool [size]`
  - Provenance tuples (`len == size`): `env_ids`, `split_tags`, `episode_keys`, `starting_state_ids`, `obs_frame_ids`, `next_obs_frame_ids`.
- **Device requirement:** `save()` snapshots tensors to CPU prior to serialization (works identically whether live store is on CPU or MPS). `load()` loads tensors onto `map_location` (`outcome_delta_keys` kept on CPU if `map_location` is MPS).
- **Return values:**
  - `save()` returns resolved `Path` to written file via atomic temp + `flush()` + `os.fsync()` + `os.replace()`.
  - `load()` returns validated `EpisodicMemoryStore`.
- **Gradient behavior:** Pure I/O; all loaded tensors have `requires_grad == False`.
- **Validation & errors:**
  - `save()`: `FileExistsError` if `path.exists() and not overwrite`; `TypeError` if `overwrite` is not `bool`; cleans up temporary `.tmp` file on any write failure so existing file on disk is untouched.
  - `load()`: `FileNotFoundError` if `path` missing; `ValueError` if missing schema keys, unsupported `store_version != 1`, `size > capacity`, shape/dtype mismatch, non-finite float arrays, duplicate `(episode_key, step_id)` entries, or any `split_tag not in {"train", "online"}` or outside `allowed_splits`.

---

### 1.5 `MemoryRetriever.query_step()` (`src/acwl/memory/retriever.py`)

**Supporting query provenance schema (`MemoryQueryMetadata`):**
```python
@dataclass(frozen=True)
class MemoryQueryMetadata:
    """Per-batch provenance required for R3 split, causal, sibling, and clone isolation."""

    env_ids: tuple[str, ...]
    split_tag: Literal["train", "val", "test", "online"]
    episode_keys: tuple[EpisodeKey, ...]
    anchor_steps: torch.Tensor              # int64 [B], t >= 0 (NEVER t + k)
    starting_state_ids: tuple[str | None, ...]
    query_frame_ids: tuple[str, ...]        # obs_frame_id of causal o_t
    target_frame_ids: tuple[str, ...] | None = None
    exclude_exact_clones: bool = False
```

**`MemoryRetriever` constructor & `query_step()` contract:**
```python
class MemoryRetriever:
    def __init__(
        self,
        store: EpisodicMemoryStore,
        *,
        top_m: int = 4,
        sim_floor: float = 0.0,
        temperature: float = 0.1,
        w_state: float = 1.0,
        w_act: float = 0.25,
        w_surp: float = 0.10,
        w_rec: float = 0.05,
        lambda_exact: float = 0.7,
        require_exact_action: bool = True,
        retrieval_scope: Literal["k0_only"] = "k0_only",
        allowed_query_splits: tuple[Literal["train", "val", "test", "online"], ...] = ("train", "val", "test", "online"),
    ) -> None: ...

    @torch.no_grad()
    def query_step(
        self,
        query_keys: torch.Tensor,                        # float32 [B, D_k]
        action_tokens: torch.Tensor,                     # int64 [B]
        action_repeats: torch.Tensor,                    # int64 [B]
        action_embeds: torch.Tensor | None,              # float32 [B, D] or None
        query_meta: MemoryQueryMetadata,
        *,
        k_step: int = 0,
        action_embeds_table: torch.Tensor | None = None, # optional float32 [num_actions, D]
        override_action_tokens: torch.Tensor | None = None,
        override_action_embeds: torch.Tensor | None = None,
        record_hits: bool = False,
    ) -> RetrievedMemoryBatch: ...
```

- **Required arguments:** `query_keys`, `action_tokens`, `action_repeats`, `action_embeds`, `query_meta`.
- **Optional arguments:** `k_step = 0`, `action_embeds_table = None`, `override_action_tokens = None` (for `action_mismatch_retrieval`), `override_action_embeds = None`, `record_hits = False`.
- **Tensor shapes & dtypes:**
  - `query_keys`: `torch.float32`, `[B, D_k]`, finite (`B >= 1`, `D_k == store.key_dim`).
  - `action_tokens`, `override_action_tokens`: `torch.int64`, `[B]` (`0 <= tok < store.num_actions`).
  - `action_repeats`: `torch.int64`, `[B]` (`>= 1`).
  - `action_embeds`, `override_action_embeds`: `torch.float32`, `[B, D]` or `None`.
  - `action_embeds_table`: `torch.float32`, `[store.num_actions, D]` or `None` (if `lambda_exact < 1.0` and `action_embeds` is provided, lookup compares `cos(A_eta(a_mem), u_b)`; if `action_embeds_table is None`, falls back cleanly to exact-match indicator `lambda_exact = 1.0`).
- **Device requirement:** Query tensors may reside on `cpu` or `mps`; output `RetrievedMemoryBatch` is returned on **`query_keys.device`**. Internal store keys are indexed on `store.device` or cached cleanly on `query_keys.device` without mutating gradients.
- **Return value:** `RetrievedMemoryBatch` of batch size `B` and slot count `M = self.top_m`.
  - **Phase A `k=0` Lock:** If `k_step > 0` (`retrieval_scope == "k0_only"`), `query_step` returns `RetrievedMemoryBatch.empty(B, self.top_m, self.store.value_num_tokens, self.store.latent_dim, device=query_keys.device)` immediately without reading the store.
  - If `len(self.store) == 0`: returns `RetrievedMemoryBatch.empty(...)` immediately.
- **Hard Eligibility Mask $E_{b, i}$ (R3 Isolation Rules — all must hold):**
  1. `mem.split_tag == "train"` (or `mem.split_tag == "online"` only when explicitly enabled in single-episode online inference). **Never `"val"` or `"test"`.**
  2. `mem.env_id == query_meta.env_ids[b]` and `mem.action_repeat == action_repeats[b]`.
  3. Anchor-locked causal boundary: `not (mem.episode_key == query_meta.episode_keys[b] and mem.step_id >= query_meta.anchor_steps[b])`.
  4. Sibling barrier: `query_meta.starting_state_ids[b] is None or mem.starting_state_id != query_meta.starting_state_ids[b]`.
  5. Exact transition clone barrier (only when `query_meta.exclude_exact_clones is True` and `query_meta.split_tag == "train"`): `not (mem.obs_frame_id == query_meta.query_frame_ids[b] and mem.action_token == eff_action[b] and mem.next_obs_frame_id == query_meta.target_frame_ids[b])`.
  6. Score eligibility threshold: `s_state[b, i] >= sim_floor` and (`mem.action_token == eff_action[b]` if `require_exact_action` else `True`).
- **Gradient behavior:** Decorated with `@torch.no_grad()`; strictly detaches `query_keys` and `action_embeds`; returns non-differentiable tensors; calls `safe_masked_softmax(..., dim=-1)` over Top-`M` scores.
- **Hit-count immutability:** `record_hits` defaults to `False`; **must be `False` whenever `query_meta.split_tag != "train"`** (raises `ValueError` if `record_hits=True` when `split_tag in ("val", "test")`), guaranteeing evaluation never mutates `store.hit_count` or `store.last_used_step`.
- **Validation & errors:**
  - `ValueError`: `k_step < 0`; `retrieval_scope != "k0_only"` in Phase A; `query_meta.exclude_exact_clones and query_meta.target_frame_ids is None`; `not query_meta.exclude_exact_clones and query_meta.target_frame_ids is not None` (eval must NEVER carry target frame IDs!); batch size mismatch across `query_keys`, actions, `repeats`, and `query_meta` tuples; out-of-range `action_tokens` or `action_repeats < 1`; non-finite `query_keys`; `record_hits=True` during `val`/`test`.
  - `TypeError`: wrong dtypes or `override_action_tokens` mismatch.

---

### 1.6 `SurpriseScorer.score()` (`src/acwl/memory/surprise.py`)

```python
@dataclass(frozen=True)
class SurpriseScoreResult:
    """Post-step surprise, prediction error, and salience scalars for one batch [B]."""

    pred_error: torch.Tensor    # float32 [B], >= 0.0
    latent_delta: torch.Tensor  # float32 [B], >= 0.0
    surprise: torch.Tensor      # float32 [B], clipped z-score or pred_error
    salience: torch.Tensor      # float32 [B], == latent_delta

class SurpriseScorer:
    def __init__(
        self,
        *,
        huber_delta: float = 1.0,
        ema_decay: float = 0.99,
        clip_z: float = 10.0,
        eps: float = 1e-6,
    ) -> None: ...

    @torch.no_grad()
    def score(
        self,
        pred_latent: torch.Tensor,         # float32 [B, N, D]
        target_next_latent: torch.Tensor,  # float32 [B, N, D]
        target_cur_latent: torch.Tensor,   # float32 [B, N, D]
        *,
        env_id: str,
        update_stats: bool = False,
    ) -> SurpriseScoreResult: ...
```

- **Required arguments:** `pred_latent`, `target_next_latent`, `target_cur_latent`, `env_id`.
- **Optional arguments:** `update_stats: bool = False`.
- **Tensor shapes & dtypes:** Inputs must all be `torch.float32` of identical shape `[B, N, D]` (`B >= 1, N >= 1, D >= 1`), finite, and on the same device (`cpu` or `mps`). Outputs are `torch.float32 [B]` on `pred_latent.device`.
- **Mathematical calculation (identical canonical space $\mathcal{S}$):**
  - Apply `F.layer_norm(..., (D,), eps=1e-5)` to `pred_latent`, `target_next_latent`, and `target_cur_latent`.
  - `pred_error[b] = F.smooth_l1_loss(ln_pred[b], ln_next[b], reduction="mean", beta=huber_delta)`.
  - `latent_delta[b] = (ln_next[b] - ln_cur[b]).abs().mean()` (non-negative state-change magnitude).
  - Running per-`env_id` scalar mean/variance (`ema_decay`) updates only when `update_stats=True` using Python/CPU `float` math (`_accum_dtype`-safe, no MPS `float64`); `surprise[b] = clamp((pred_error[b] - mean) / max(std, eps), -clip_z, clip_z)` (or `0.0` before stats warm up when `count < 2`).
- **Gradient behavior:** `@torch.no_grad()`, strictly detached outputs (`requires_grad == False`).
- **Validation & errors:**
  - `TypeError`: wrong input types/dtypes, non-`bool` `update_stats`.
  - `ValueError`: shape mismatch, `ndim != 3`, zero dims, empty `env_id`, device mismatch across the 3 tensors, non-finite entries.

---

### 1.7 `M3SequenceBatch` (`src/acwl/training/m3_dataset.py`)

*(Authoritative contract superseding the misnumbered `§3.1` reference in V3 §6.)*

```python
@dataclass(frozen=True)
class M3SequenceBatch:
    """Causal M3 sequence batch retaining full episode, anchor, sibling, and frame-clone isolation metadata."""

    context_obs: torch.Tensor                        # uint8 [B, K, H_img, W_img, 3]
    context_actions: torch.Tensor                    # int64 [B, max(K - 1, 0)]
    context_mask: torch.Tensor                       # bool  [B, K]
    rollout_actions: torch.Tensor                    # int64 [B, H]
    action_repeats: torch.Tensor                     # int64 [B, H] (>= 1 on valid, >= 1 placeholder on padded)
    target_obs: torch.Tensor                         # uint8 [B, H, H_img, W_img, 3]
    valid_mask: torch.Tensor                         # bool  [B, H]
    terminated: torch.Tensor                         # bool  [B, H]
    truncated: torch.Tensor                          # bool  [B, H]
    episode_keys: tuple[EpisodeKey, ...]             # len = B
    step_ids: torch.Tensor                           # int64 [B, H] (-1 on padded positions)
    context_obs_frame_ids: tuple[tuple[str, ...], ...] # [B][K], "" on left padding
    target_obs_frame_ids: tuple[tuple[str, ...], ...]  # [B][H], "" on padded tails
    starting_state_ids: tuple[str | None, ...]       # len = B
    split_tag: Literal["train", "val", "test"]

    def to(self, device: torch.device | str) -> M3SequenceBatch: ...

    def to_query_metadata(self, *, for_training: bool) -> MemoryQueryMetadata: ...
```

- **Required arguments:** All 15 fields (`to_query_metadata` takes keyword-only `for_training: bool`).
- **Tensor shapes & dtypes:** Identical to M2 `M2SequenceBatch` (`src/acwl/training/dataset.py:16-84`) plus `action_repeats` (`torch.int64 [B, H]`), `context_obs_frame_ids` (`B x K` nested `tuple[str, ...]`), `target_obs_frame_ids` (`B x H` nested `tuple[str, ...]`), `starting_state_ids` (`len = B`), and `split_tag`.
- **Device requirement:** All 9 tensor fields must share the same `torch.device`; `.to(device)` moves all 9 tensors while preserving immutable metadata tuples.
- **Return values:** Frozen dataclass instance; `to_query_metadata(for_training=...)` constructs `MemoryQueryMetadata` using:
  - `anchor_steps = self.step_ids[:, 0]` (`int64 [B]`, verified `>= 0`),
  - `query_frame_ids = tuple(row[-1] for row in self.context_obs_frame_ids)`,
  - `target_frame_ids = tuple(row[0] for row in self.target_obs_frame_ids) if for_training else None`,
  - `exclude_exact_clones = for_training`.
  **Note:** `to_query_metadata(for_training=False)` strips `target_obs_frame_ids` completely (`None`), guaranteeing zero target-frame inspection in evaluation!
- **Gradient behavior:** Batch tensors are `uint8`/`int64`/`bool` (`requires_grad == False`).
- **Validation & errors (`__post_init__`):**
  - Enforces all M2 shape/dtype checks (`context_obs`, `target_obs`, `context_actions`, `context_mask`, `rollout_actions`, `valid_mask`, `terminated`, `truncated`, `step_ids`).
  - `split_tag not in ("train", "val", "test")` -> `ValueError`.
  - `action_repeats.shape != (B, H)` or `dtype != int64` -> `ValueError`/`TypeError`; `(action_repeats[valid_mask] < 1).any()` or `(action_repeats < 1).any()` -> `ValueError`.
  - `step_ids[:, 0] < 0` on valid `valid_mask[:, 0]`, or `(step_ids[~valid_mask] != -1).any()` -> `ValueError`.
  - `context_mask[:, -1]` not all `True` -> `ValueError` (anchor observation `o_t` is mandatory).
  - `len(context_obs_frame_ids) != B` or any row `len != K`, or empty frame ID on `context_mask == True` -> `ValueError`.
  - `len(target_obs_frame_ids) != B` or any row `len != H`, or empty frame ID on `valid_mask == True` -> `ValueError`.
  - `len(starting_state_ids) != B` or non-empty check on non-`None` strings -> `ValueError`.
  - `to_query_metadata(for_training=True)` raises `ValueError` if `self.split_tag != "train"`.

---

### 1.8 `M3ReplaySampler` (`src/acwl/training/m3_dataset.py`)

```python
class M3ReplaySampler:
    def __init__(
        self,
        store: EpisodeReplayStore,
        *,
        context_length: int,
        horizon: int,
        split_tag: Literal["train", "val", "test"],
        episode_keys: Collection[EpisodeKey] | None = None,
        exclude_episode_keys: Collection[EpisodeKey] | None = None,
        env_id: str | None = None,
        run_id: str | None = None,
        counterfactual_index_path: str | Path | None = None,
        starting_state_id_by_episode: Mapping[EpisodeKey, str] | None = None,
    ) -> None: ...

    @property
    def context_length(self) -> int: ...
    @property
    def horizon(self) -> int: ...
    @property
    def obs_shape(self) -> tuple[int, int, int]: ...
    @property
    def split_tag(self) -> Literal["train", "val", "test"]: ...
    @property
    def episode_keys(self) -> tuple[EpisodeKey, ...]: ...
    def __len__(self) -> int: ...

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator | int | None = None,
    ) -> M3SequenceBatch: ...

    def iter_batches(
        self,
        batch_size: int,
        rng: np.random.Generator | int | None = None,
        shuffle: bool = False,
    ) -> Iterator[M3SequenceBatch]: ...
```

- **Required arguments:** `store`, keyword-only `context_length`, `horizon`, `split_tag`.
- **Optional arguments:** `episode_keys`, `exclude_episode_keys`, `env_id`, `run_id`, `counterfactual_index_path`, `starting_state_id_by_episode`.
- **Return values & shapes:** `sample_batch` / `iter_batches` yield CPU `M3SequenceBatch` instances constructed lazily via `store._filtered_episode_chains(...)` in canonical sorted `EpisodeKey` order (reusing M2's lazy `get_frame` LRU cache).
- **Device requirement:** Yields CPU tensors; trainer transfers via `batch.to(device)`.
- **Gradient behavior:** Non-differentiable data loader.
- **Validation & errors:**
  - `TypeError`: `store` not `EpisodeReplayStore`; non-int `context_length`/`horizon`; non-bool `shuffle`; non-iterable filters.
  - `ValueError`: `split_tag not in ("train", "val", "test")`; both `counterfactual_index_path` and `starting_state_id_by_episode` conflicting; mixed observation resolutions (`store._assert_uniform_resolution`); empty resulting sample set; counterfactual split contamination (when `counterfactual_index_path` is given and any covered `EpisodeKey` maps to a different counterfactual `split` than `self.split_tag` -> raises `ValueError`!).

---

### 1.9 `MemoryConditionedBridge.forward()` (`src/acwl/models/memory_bridge.py`)

```python
@dataclass(frozen=True)
class BridgeOutput:
    """Residual latent correction and scalar gate values from MemoryConditionedBridge."""

    z_hat_mem: torch.Tensor    # float32 [B, N, D]
    gate_values: torch.Tensor  # float32 [B], effective tanh(alpha_mem) * g_conf * row_has_mem

class MemoryConditionedBridge(nn.Module):
    def __init__(
        self,
        *,
        latent_dim: int = 128,
        num_heads: int = 4,
        num_mem_tokens: int = 4,
        mlp_hidden_dim: int | None = None,
        init_alpha_mem: float = 0.0,
    ) -> None: ...

    def forward(
        self,
        z_hat_base: torch.Tensor,          # float32 [B, N, D]
        retrieved: RetrievedMemoryBatch,
    ) -> BridgeOutput: ...
```

- **Required arguments:** `z_hat_base`, `retrieved`.
- **Optional arguments (forward):** None.
- **Tensor shapes & dtypes:**
  - `z_hat_base`: `torch.float32`, `[B, N, D]` (`B >= 1, N >= 1, D == self.latent_dim`).
  - `retrieved.outcome_deltas`: `torch.float32`, `[B, M, N_mem, D]`.
  - Outputs: `z_hat_mem` `torch.float32 [B, N, D]`, `gate_values` `torch.float32 [B]`.
- **Device requirement:** `z_hat_base`, `retrieved`, and `MemoryConditionedBridge` parameters must reside on the same `torch.device` (`cpu` or `mps`).
- **Mathematical implementation (Banning `nn.MultiheadAttention`):**
  1. `row_has_mem = retrieved.valid_mask.any(dim=-1)` (`bool [B]`).
  2. Compute explicit multi-head cross-attention directly via `safe_masked_softmax` (NEVER `nn.MultiheadAttention(key_padding_mask=...)`, which generates `NaN` on all-masked rows):
     - Queries $Q = W_q(\text{LN}_D(\hat{z}_{\text{base}}))$ `[B, num_heads, N, D_h]`.
     - Weighted retrieved keys/values: weight `retrieved.outcome_deltas` by `retrieved.weights.unsqueeze(-1).unsqueeze(-1)`, flatten `(M, N_mem)` -> `[B, M * N_mem, D]`, project `K = W_k(kv_in)` and `V = W_v(kv_in)` reshaped to `[B, num_heads, M * N_mem, D_h]`, and build `kv_valid = retrieved.valid_mask.unsqueeze(-1).expand(B, M, N_mem).reshape(B, M * N_mem)` (`bool`).
     - Logits $L = (Q K^\top) / \sqrt{D_h}$ `[B, num_heads, N, M * N_mem]`; weights $A = \text{safe\_masked\_softmax}(L, \text{kv\_valid}.\text{unsqueeze}(1).\text{unsqueeze}(2), \text{dim}=-1)$.
  3. Fuse residual MLP + zero-init confidence gate:
     $$\text{gate}_b = \tanh(\alpha_{\text{mem}}) \cdot \sigma(w_g \cdot R.\text{max\_similarity}_b + b_g) \cdot \mathbb{I}[\text{row\_has\_mem}_b]$$
     $$\hat{z}^{\text{mem}}_{b} = \hat{z}^{\text{base}}_b + \text{gate}_b[:, \text{None}, \text{None}] \cdot \text{MLP}(\text{AttnOut}_b)$$
  4. **Strict Parity Bypass:** On rows where `~row_has_mem[b]` OR when `not bool(row_has_mem.any().item())`, exact mask `torch.where(row_has_mem[:, None, None], z_hat_base + delta, z_hat_base)` ensures **zero bit alteration (`max_abs_diff == 0.0`)** relative to `z_hat_base`; when `alpha_mem == 0.0`, `torch.tanh(0.0) == 0.0` multiplies `delta` by `0.0` so `z_hat_mem == z_hat_base` (`max_abs_diff == 0.0`).
- **Gradient behavior:** Differentiable w.r.t. `z_hat_base` and all bridge parameters (`alpha_mem`, projections, `gate_weight/bias`, `mlp`). All-invalid rows (`~row_has_mem[b]`) produce exact zero gradient contribution into bridge parameters and identity gradient (`1.0`) into `z_hat_base[b]`; valid rows at `alpha_mem == 0.0` produce non-zero finite gradient on `alpha_mem` so optimization escapes zero-init on step 1.
- **Validation & errors:**
  - `TypeError`: wrong input types, non-`float32` `z_hat_base`.
  - `ValueError`: `z_hat_base.ndim != 3`, `D != self.latent_dim`, `retrieved` batch/token mismatch vs `z_hat_base`, `num_mem_tokens` mismatch, non-finite inputs, device mismatch.

---

### 1.10 `MemoryAugmentedWorldModel.forward()` (`src/acwl/models/memory_world_model.py`)

```python
@dataclass(frozen=True)
class MemoryWorldModelOutput:
    """Outputs of MemoryAugmentedWorldModel compatible with M2 losses and diagnostics."""

    z_context: torch.Tensor                  # float32 [B, N, D]
    pred_latents: torch.Tensor               # float32 [B, H, N, D] (memory-conditioned)
    target_latents: torch.Tensor | None      # float32 [B, H, N, D] or None (detached sg)
    action_embeds: torch.Tensor              # float32 [B, H, D]
    pred_latents_base: torch.Tensor          # float32 [B, H, N, D] (step-by-step F_theta output before bridge correction)
    gate_values: torch.Tensor                # float32 [B, H] (non-zero only at k=0 in Phase A)
    retrieval_hit_mask: torch.Tensor         # bool    [B, H]
    max_similarity: torch.Tensor             # float32 [B, H]
    retrieved_k0: RetrievedMemoryBatch | None

class MemoryAugmentedWorldModel(nn.Module):
    def __init__(
        self,
        base_model: WorldModel,
        bridge: MemoryConditionedBridge,
        retriever: MemoryRetriever | None = None,
        *,
        key_grid_size: Literal[2, 4] = 2,
        value_grid_size: int = 2,
        freeze_base_model: bool = True,
        retrieval_scope: Literal["k0_only"] = "k0_only",
    ) -> None: ...

    def forward(
        self,
        context_obs_hwc: torch.Tensor,            # uint8 [B, K, H_img, W_img, 3] or [B, H_img, W_img, 3]
        rollout_actions: torch.Tensor,            # int64 [B, H]
        target_obs_hwc: torch.Tensor | None = None, # uint8 [B, H, H_img, W_img, 3] or None
        context_actions: torch.Tensor | None = None, # int64 [B, max(K-1, 0)] or None
        context_mask: torch.Tensor | None = None, # bool  [B, K] or None
        action_mask: torch.Tensor | None = None,  # bool  [B, H] or None
        *,
        action_repeats: torch.Tensor | None = None, # int64 [B, H] (defaults to ones if None)
        query_meta: MemoryQueryMetadata | None = None,
        eval_mode: Literal[
            "normal",
            "zeroed_bridge",
            "retrieval_shuffled",
            "action_mismatch",
        ] = "normal",
        eval_seed: int = 0,
    ) -> MemoryWorldModelOutput: ...
```

- **Required arguments:** `context_obs_hwc`, `rollout_actions`.
- **Optional arguments:** `target_obs_hwc`, `context_actions`, `context_mask`, `action_mask`, `action_repeats`, `query_meta`, `eval_mode = "normal"`, `eval_seed = 0`.
- **Constructor & Phase-A Enforcement:**
  - Enforces `freeze_base_model == True` (raises `NotImplementedError` if `False` in `M3 Phase A`) and `retrieval_scope == "k0_only"` (raises `ValueError` otherwise).
  - Validates `bridge.latent_dim == base_model.latent_dim` and `retriever.store.latent_dim == base_model.latent_dim` when `retriever` is provided.
  - `self.train(mode)` always keeps `self.base_model` in `.eval()` with `requires_grad_(False)` and sets only `self.bridge.train(mode)`.
- **Forward Rollout & Evaluation Control Modes:**
  1. Encode `z_context = base_model.encode_context(...)` (`[B, N, D]`), `action_embeds = base_model.action_encoder(rollout_actions, valid_mask=action_mask)` (`[B, H, D]`), and optional detached `target_latents` (when `target_obs_hwc is not None`). Under `freeze_base_model=True`, compute `z_context` and `action_embeds` cleanly without creating `base_model` parameter gradients (all `base_model` params have `requires_grad=False`).
  2. **Step `k = 0` (`k0_only` Phase A):**
     - `z_hat_base_0 = base_model.predictor.step(z_context, action_embeds[:, 0], grid_shape=grid_shape)`.
     - If `retriever is None` or `eval_mode == "zeroed_bridge"` or `query_meta is None` (only permitted when `retriever is None` or explicit parity check): `retrieved_k0 = RetrievedMemoryBatch.empty(...)`; `z_hat_mem_0 = bridge(z_hat_base_0, retrieved_k0)` (exact bit-for-bit `z_hat_base_0`).
     - Else: compute causal `q_0 = project_spatial_key(base_model.encode_target(last_context_frame), grid_shape, key_grid_size)` under `torch.no_grad()`.
       - If `eval_mode == "action_mismatch"`: compute seeded wrong actions `a'_b = (a_b + delta_b) % num_actions` (`delta_b in [1, num_actions-1]`), embed `override_embeds = base_model.action_encoder(a'_b)` under `no_grad`, and pass `override_action_tokens=a'_b, override_action_embeds=override_embeds` to `retriever.query_step(...)` while **`z_hat_base_0` continues using true `action_embeds[:, 0]`**!
       - Call `retrieved_k0 = retriever.query_step(q_0, rollout_actions[:, 0], repeats[:, 0], action_embeds[:, 0].detach(), query_meta, k_step=0, record_hits=...)`.
       - If `eval_mode == "retrieval_shuffled"`: generate permutation `perm = torch.randperm(B, generator=cpu_gen)` on CPU (`eval_seed`) and **jointly permute** `(outcome_deltas, weights, valid_mask, max_similarity, mean_surprise, retrieved_indices)` along dim `0`.
       - Compute `bridge_out = bridge(z_hat_base_0, retrieved_k0)` -> `z_hat_mem_0 = bridge_out.z_hat_mem`.
  3. **Steps `k = 1 .. H-1` (`k0_only` Phase A):**
     - No retrieval and no bridge calls; execute `z_hat_cur = base_model.predictor.step(z_hat_cur, action_embeds[:, k], grid_shape=grid_shape)`. Record `gate_values[:, k] = 0.0`, `retrieval_hit_mask[:, k] = False`, `max_similarity[:, k] = 0.0`.
- **Device & Gradient behavior:** Runs on `context_obs_hwc.device` (`cpu` or `mps`). Only `self.bridge` receives gradients; every `base_model` parameter (`online_encoder`, `target_encoder`, `context_module`, `action_encoder`, `predictor`) maintains `requires_grad=False` and `grad is None`.
- **Validation & errors:**
  - `RuntimeError`: `eval_mode != "normal"` called when `self.training == True`; non-`k0_only` retrieval requested.
  - `ValueError`: `retriever is not None` and `query_meta is None` while `eval_mode != "zeroed_bridge"`; mismatched `action_repeats` shape/dtype/values; invalid `context_obs_hwc`/`rollout_actions` shapes/dtypes.

---

### 1.11 `M3Trainer.train_step()` and `M3Trainer.evaluate()` (`src/acwl/training/m3_trainer.py`)

```python
class M3Trainer:
    def __init__(
        self,
        world_model: MemoryAugmentedWorldModel,
        *,
        optimizer: torch.optim.Optimizer,
        config: TrainerConfig | Any | None = None,
        horizon_weights: Sequence[float] | None = None,
        huber_delta: float = 1.0,
        normalize_features: bool = True,
        one_step_weight: float = 0.5,
        variance_gamma: float = 1.0,
        lambda_var: float = 0.0,   # Mode 1 default: frozen encoder, no encoder reg updates needed
        lambda_cov: float = 0.0,
        grad_clip_norm: float = 1.0,
        device: str | torch.device = "cpu",
        output_dir: str | Path | None = None,
        scheduler: Any | None = None,
    ) -> None: ...

    def train_step(self, batch: M3SequenceBatch) -> dict[str, float]: ...

    def evaluate(
        self,
        val_sampler: M3ReplaySampler,
        *,
        batch_size: int,
        eval_seed: int = 0,
        mode: Literal[
            "normal",
            "zeroed_bridge",
            "retrieval_shuffled",
            "action_mismatch",
        ] = "normal",
        shuffle_actions: bool = False,
    ) -> dict[str, float]: ...
```

- **Required arguments:**
  - `train_step(batch)`: `M3SequenceBatch` (must have `split_tag == "train"`).
  - `evaluate(val_sampler, *, batch_size)`: `M3ReplaySampler` (`batch_size >= 1`).
- **Optional arguments:** `eval_seed: int = 0`, `mode = "normal"`, `shuffle_actions: bool = False` in `evaluate()`.
- **Device requirement:** `self.world_model` lives on `self.device` (`cpu` or `mps`); `train_step` and `evaluate` move each batch via `batch.to(self.device)`.
- **Return values:**
  - `train_step` -> `dict[str, float]` containing `step`, `loss`, `pred_loss`, `one_step_loss`, `reg_loss`, `var_loss`, `cov_loss`, `loss_h1..h{H}`, `grad_norm`, `ema_param_dist` (`0.0` in Mode 1), `alpha_mem`, `retrieval_hit_rate`, `mean_top1_sim`, `gate_activation_mean`, latent diagnostics, and `collapse_warning_count`.
  - `evaluate` -> `dict[str, float]` containing `val_loss`, `val_1step_loss`, `val_loss_h1..h{H}`, `num_valid_windows`, `val_retrieval_hit_rate`, `val_mean_top1_sim`, `val_gate_activation_mean`, and when `mode == "action_mismatch"` additionally reports matched-validity `both_valid_count`, `both_valid_val_loss`, and `both_valid_val_1step_loss`, comparing cleanly on identical active-gate windows (`V3 §5.1`).
- **Gradient & State Immutability Behavior:**
  - **`train_step`:** Snapshots/verifies frozen `base_model` + `target_encoder` remain `.eval()`, `requires_grad=False`, `grad is None`, and exact weight equality after optimizer step (`ema_update()` returns `0.0`). Clips gradients strictly over `self.world_model.online_parameters()` (bridge parameters only) after `check_finite_loss_and_grads`.
  - **`evaluate`:** Runs inside `model.eval()` and `with torch.no_grad():`. Takes pre/post snapshots of `world_model.parameters()`, `world_model.buffers()`, `_snapshot_optimizer_tensors(self.optimizer)`, AND `episodic_store` counters (`hit_count`, `last_used_step`, `len(store)`), raising `RuntimeError` if **any** parameter, buffer, optimizer state, or store record/counter changed across any of the 4 evaluation modes. Passes `for_training=False` to `batch.to_query_metadata` so `target_obs_frame_ids` is `None`.
- **Validation & errors:**
  - `InvalidBatchError`: non-`M3SequenceBatch`, `batch.split_tag != "train"` in `train_step`, out-of-range tokens, empty `valid_mask`, invalid `context_mask[:, -1]`.
  - `RuntimeError`: non-finite loss/gradients, frozen `base_model` parameter mutation/gradient, `evaluate()` state mutation, `target_encoder` grad leak.
  - `TypeError` / `ValueError`: non-`M3ReplaySampler` in `evaluate()`, invalid `mode` string, bool `batch_size`/`eval_seed`/`shuffle_actions`.

---

## 2. Retrieval Scope Lock (`k = 0` Only in `M3 Phase A`)

### 2.1 Locked `M3 Phase A` Causal Invariant
For all experiments `M3.1–M3.4` (`M3 Phase A`), retrieval is **strictly locked to `k = 0`**:
1. At `k = 0`, the retrieval query $q_t^{(0)}$ is computed exclusively from the latest causally observed pixel frame `o_t = context_obs[:, -1]` encoded by the frozen `target_encoder` $E_\xi$ and shared spatial operator $\kappa_{g_k}$.
2. Because stored `EpisodicMemoryRecord.state_key` vectors were encoded by the exact same frozen $E_\xi$ and $\kappa_{g_k}$, `k = 0` lookup operates inside a **zero-gap exact metric space** ($\cos(q_t^{(0)}(o), k(o)) = 1.0$).
3. Future ground-truth observations (`target_obs = o_{t+1..t+H}`) **never** enter retrieval encoding, similarity scoring, or attention weights. During evaluation (`for_training=False`), even `target_obs_frame_ids` are stripped (`None`) from `MemoryQueryMetadata`; during training, `target_obs_frame_ids` may enter solely as an opaque equality string guard for exact-transition clone exclusion.
4. For rollout horizons $k \in \{1, \dots, H - 1\}$, `MemoryRetriever` and `MemoryConditionedBridge` are **not invoked**. Instead, `M3` propagates $\hat{z}^{\text{mem}}_{t+1}$ recursively through M2's frozen `F_theta`:
   $$\hat{z}^{\text{mem}}_{t+k+1} = F_\theta\!\big(\hat{z}^{\text{mem}}_{t+k}, A_\eta(a_{t+k}), \text{grid\_shape}\big)$$
   This focuses `M3 Phase A` cleanly on the immediate pre-condition question (`k=0` state-action outcome correction, e.g., `door_toggled` vs `wall_blocked` on step `0 -> 1`) without injecting uncalibrated rollout drift noise into episodic queries.

### 2.2 Deferred Multi-Step (`k >= 1`) Experiment & Promotion Criteria
Re-querying memory at rollout steps $k \ge 1$ using predicted states $q_{t+k}^{(k)} = \kappa_{g_k}(\hat{z}^{\text{mem}}_{t+k}.\text{detach}())$ is **explicitly deferred** to a separate post-Phase-A experiment and **must not** be enabled until all four measurable gates are satisfied on held-out validation windows (without touching final test data):

| Gate | Metric Definition | Required Promotion Threshold |
|---|---|---|
| **G1. Positive Alignment Gap at `k = 1..3`** | $\Delta_{\cos}(k) = \mathbb{E}[\cos(\kappa_{g_k}(\hat{z}_{t+k}), \kappa_{g_k}(E_\xi(o_{t+k})))] - \mathbb{E}[\cos(\kappa_{g_k}(\hat{z}_{t+k}), \kappa_{g_k}(E_\xi(o_{\text{rand}})))]$ | $\Delta_{\cos}(k) \ge +0.05$ with paired bootstrap 95% CI strictly $> 0$ for each enabled horizon $k$ |
| **G2. Multi-Step Retrieval Precision** | Top-1 retrieved `(env, action, repeat)` semantic outcome cosine agreement vs ground-truth $\Delta z_{t+k}$ using query $q_{t+k}^{(k)}$ above calibrated $\tau_{\text{sim}}$ | Outcome cosine agreement $> 0.30$ and false-hit rate on wrong state buckets $\le 0.25$ |
| **G3. Causal Anchor Lock** | Adversarial `tests/test_m3_leakage.py` with `k_step > 0` | `0` violations of `mem.step_id >= anchor_step_t` (anchored at `t`, never `t + k`) and `0` sibling `starting_state_id` hits |
| **G4. Multi-Seed Empirical Gain Over `k0_only`** | `val_loss_h2..h4` and counterfactual multi-step `distinct_outcome_top1` on `3+` seeds | Mean `val_loss_h2..h4` strictly beats **both** `k0_only` and `zeroed_memory_bridge` without regressing `val_1step_loss` by $> 2\%$ |

---

## 3. Safe Masked Softmax Specification (`src/acwl/memory/ops.py`)

### 3.1 Defects Found in V3 §2.1 Pseudocode
Reviewing `M3_MEMORY_ARCHITECTURE_DESIGN_V3.md` lines 63–85 identifies four concrete defects fixed in V3.1:
1. **Hardcoded `-1e9` fill (`V3 L78`):** Overflows `float16` (`min = -65504`) and silently corrupts softmax maxima whenever legitimate valid logits fall below `-1e9`. Must use `torch.finfo(logits.dtype).min`.
2. **Assumed `dim = -1` (`V3 L79`):** `torch.zeros_like(logits[..., :1])` fails shape broadcasting whenever `dim != -1` (e.g., `dim=1` on `[B, M, N]`). Must use `torch.zeros_like(row_max)`.
3. **Unchecked `NaN`/`Inf` in valid & invalid positions (`V3 L78-80`):** Subtracting `logits - max_val.detach()` directly before masking can compute `NaN`/`Inf` in intermediate buffers if invalid positions carry `-inf`/`nan` OR if valid positions carry non-finite values. Valid positions must be explicitly validated finite, and invalid positions zeroed *before* subtraction.
4. **Zero-length reduction dimension (`logits.shape[dim] == 0`):** `.max(dim=dim)` throws `RuntimeError` if called on empty memory logits (`N = 0`).

### 3.2 Canonical V3.1 Implementation

```python
def safe_masked_softmax(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    dim: int = -1,
    validate_finite: bool = True,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute softmax strictly over ``valid_mask == True`` slots, returning exact zeros on all-False rows.

    Safely avoids ``-inf`` inside ``exp()`` and ``0/0`` division in forward and backward passes
    across CPU and Apple MPS in ``torch.float32``.
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}")
    if not isinstance(valid_mask, torch.Tensor):
        raise TypeError(f"valid_mask must be a torch.Tensor, got {type(valid_mask).__name__}")
    if not logits.is_floating_point():
        raise TypeError(f"logits must have floating-point dtype, got {logits.dtype}")
    if valid_mask.dtype != torch.bool:
        raise TypeError(f"valid_mask must have dtype torch.bool, got {valid_mask.dtype}")
    if valid_mask.shape != logits.shape:
        raise ValueError(
            f"valid_mask shape {tuple(valid_mask.shape)} must match logits shape {tuple(logits.shape)}"
        )
    if valid_mask.device != logits.device:
        raise ValueError(
            f"valid_mask device ({valid_mask.device}) must match logits device ({logits.device})"
        )
    if logits.ndim == 0:
        raise ValueError("logits must have at least 1 dimension")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError(f"eps must be a finite positive float, got {eps!r}")

    norm_dim = dim if dim >= 0 else logits.ndim + dim
    if norm_dim < 0 or norm_dim >= logits.ndim:
        raise ValueError(f"dim={dim} out of range for tensor rank {logits.ndim}")

    # Empty store / zero-candidate fast path avoids RuntimeError in .max(dim=...).
    if logits.shape[norm_dim] == 0:
        return logits * 0.0

    if validate_finite and bool(valid_mask.any().item()):
        if not bool(torch.isfinite(logits[valid_mask]).all().item()):
            raise ValueError("logits contain NaN or Inf at valid_mask == True positions")

    dtype_min = torch.finfo(logits.dtype).min
    has_valid = valid_mask.any(dim=norm_dim, keepdim=True)

    # 1. Dtype-appropriate finite floor strictly for row-max reduction.
    floor_tensor = logits.new_full((), dtype_min)
    masked_for_max = torch.where(valid_mask, logits, floor_tensor)
    row_max = masked_for_max.max(dim=norm_dim, keepdim=True).values
    max_val = torch.where(has_valid, row_max, torch.zeros_like(row_max))

    # 2. Pre-zero invalid logits BEFORE subtraction so invalid -inf/NaN never enter arithmetic or grads.
    clean_logits = torch.where(valid_mask, logits, logits.new_zeros(()))
    shifted = torch.where(valid_mask, clean_logits - max_val.detach(), logits.new_zeros(()))

    # Every valid row has at least one shifted == 0 -> exp(0) == 1.0 -> denom >= 1.0;
    # all-invalid rows have exp_vals == 0 and denom clamped to eps, then explicitly zero-replaced.
    exp_vals = torch.exp(shifted) * valid_mask.to(dtype=logits.dtype)
    denom = exp_vals.sum(dim=norm_dim, keepdim=True).clamp_min(float(eps))
    probs = exp_vals / denom
    return torch.where(has_valid, probs, logits.new_zeros(()))
```

### 3.3 Required `safe_masked_softmax` Tests (`tests/test_m3_safety.py`)
Must execute identically on **`device="cpu"`** and (when `torch.backends.mps.is_available()`) **`device="mps"`** in `torch.float32`:
1. **Extreme valid logits:** rows containing `[-1e20, -1e20 + 1.0]` (below V3's old `-1e9`), `[+1e30, +1e30 - 2.0]`, and `[-1e37, +1e37]` -> verify exact softmax ratios vs analytical float computation, `0` `NaN`/`Inf` in outputs and `.backward()` `logits.grad`.
2. **Dirty invalid slots:** set `logits[~valid_mask] = float("-inf")` and `float("nan")` while `valid_mask` selects finite logits -> assert exact finite outputs and **exact `0.0`** gradients on invalid slots (`logits.grad[~valid_mask] == 0`).
3. **Non-finite valid-logit rejection:** place `NaN` or `+Inf` inside a `valid_mask == True` position -> assert `ValueError`.
4. **Mixed-validity batches:** rows `[valid hits, single valid slot, all-False row]` in one batch -> assert valid rows sum to `1.0` (`atol=1e-6`), all-False row yields exact `0.0` outputs AND exact `0.0` `.backward()` gradients without contaminating valid rows' gradients.
5. **All-invalid rows & empty store (`shape[dim] == 0`):** forward + `.backward()` -> exact `0.0` output and zero finite gradients (`requires_grad=True` retained cleanly).
6. **Non-last `dim` (`dim = 1` on `[B, M, N]`):** verify axis generality vs V3's broken `logits[..., :1]`.
7. **Device & dtype rejection:** `valid_mask` on wrong device or non-`bool` dtype -> `ValueError` / `TypeError`.

---

## 4. Measurable Acceptance Criteria (`M3.1–M3.4`)

> **Verification Status Note:** M3 has **not** yet been implemented or executed. None of the M3 criteria below are claimed as passing yet; every gate requires post-implementation execution under `pytest -v -W error`.

| Gate Domain | Measurable Acceptance Criterion | Verification Test File(s) |
|---|---|---|
| **1. Exact M2 Parity** | On CPU and MPS (`float32`), `MemoryAugmentedWorldModel` initialized from frozen M2 checkpoint (`a320131`) produces `max_abs_diff == 0.0` against raw M2 `WorldModel.forward` for: (a) empty store (`len == 0`), (b) `alpha_mem == 0.0` with active hits, (c) all-invalid rows inside mixed batches, and (d) `eval_mode="zeroed_bridge"`. M3 checkpoint save/load round-trip matches `max_abs_diff == 0.0`. | `tests/test_m3_bridge_parity.py`, `tests/test_m3_safety.py` |
| **2. Retrieval Alignment (`k = 0`)** | `cos(query_k0(o_t), store.state_keys[i]) >= 0.999999` (`atol <= 1e-6`) on identical MiniGrid frames; `DoorKey` `facing_door` vs `facing_wall` `g_k in {2, 4}` similarity < duplicate threshold while `outcome_sim(0, 0) == 1.0` merges identical static frames cleanly; deferred `k >= 1` alignment gap measured & logged without breaking `k0_only` lock; `target_encoder` stays `.eval()`, `requires_grad=False`, `grad is None`. | `tests/test_m3_alignment.py`, `tests/test_m3_memory_store.py` |
| **3. Leakage Prevention** | **0 violations** across all adversarial checks: (a) counterfactual branch `b` with `starting_state_id=S` receives `0` hits from all `6` siblings sharing `S`; (b) `k_step > 0` returns empty batch under `k0_only`; (c) anchor `t` blocks `mem.step_id >= t` in same episode; (d) adding `"val"` or `"test"` `split_tag` to store raises `ValueError`; (e) counterfactual index split mismatch in `M3ReplaySampler` raises `ValueError`; (f) `for_training=False` guarantees `query_meta.target_frame_ids is None` and `record_hits=True` raises `ValueError` during `val`/`test`. | `tests/test_m3_leakage.py`, `tests/test_m3_dataset.py` |
| **4. Memory Persistence** | `EpisodicMemoryStore.save(overwrite=False)` raises `FileExistsError` on existing files; simulated write failure preserves pre-existing `episodic_store.pt` byte-for-byte with zero orphaned `.tmp` files; `save -> load` round-trip satisfies `torch.equal` on every backing tensor (`state_keys`, `outcome_deltas`, `outcome_delta_keys`) and exact provenance metadata equality; CPU-saved stores load cleanly onto MPS (`outcome_delta_keys` kept CPU). | `tests/test_m3_memory_store.py` |
| **5. Bridge-Only Training** | Across `>= 5` `M3Trainer.train_step` steps: all `base_model` and `target_encoder` parameter tensors remain **bit-for-bit equal** (`torch.equal`) to initialization with `grad is None`; `ema_update()` returns `0.0`; `alpha_mem` & bridge parameters receive finite non-zero updates; `M3Trainer.evaluate(...)` leaves all weights, buffers, optimizer tensors, AND `EpisodicMemoryStore` counters (`hit_count`, `last_used_step`, `len`) byte-identical across all 4 `mode`s (`normal`, `zeroed_bridge`, `retrieval_shuffled`, `action_mismatch`). | `tests/test_m3_trainer.py` |
| **6. CPU & MPS Numerical Safety** | All M0/M1/M2 (`91` existing tests) plus all new M3 tests pass under `pytest -v -W error` on CPU and Apple MPS (where `torch.backends.mps.is_available()`), with zero `NaN`/`Inf` in extreme-logit (`-1e20`, `+1e30`), mixed-validity, all-invalid, and empty-store forward + backward passes, and zero `torch.float64` MPS runtime errors. | `tests/test_m3_safety.py`, full suite `pytest -v -W error` |

---

## Remaining Unresolved Empirical Hyperparameters (Non-Blocking for Coding Start)

All interfaces, tensor contracts, isolation rules, and numerical safety mechanisms are **frozen**. Only three empirical scalar/grid choices remain delegated to **validation-only selection during `M3.3`** (strictly parameterized in `M3Config` and forbidden from test-set tuning):
1. `key_grid_size` ($g_k = 2$ vs. $g_k = 4$).
2. Validation-calibrated thresholds $\tau_{\text{sim}}$ (`sim_floor`) and $\tau_{\text{outcome\_dedup}}$.
3. Controlled post-Phase-A `k >= 1` experiment trigger (enabled only if all four gates G1–G4 in §2.2 pass).
