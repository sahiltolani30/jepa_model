# 04 — Model Selection and Architectural Choices

This document specifies model capacity constraints, component selection criteria, and hyperparameter configuration boundaries for ACWL, grounded in `docs/00_PROJECT_BRIEF.md` §4–§6, `docs/02_MATHEMATICAL_SPEC.md`, and `docs/06_IMPLEMENTATION_PLAN.md`.

> **Freezing Rule (`docs/00_PROJECT_BRIEF.md` §6):** Concrete architectural dimensions, schedules, and thresholds not fixed in `00`, `02`, or `06` are marked **`[PROPOSAL — requires approval before freezing]`**. Proposed values serve as initial defaults for pilot runs; final values and evaluation thresholds must be selected from a pilot run and frozen before final evaluation.

---

## 1. Selection Criteria (Grounded in `00` §4 and `02`)

1. **Compact Trainable CNN vs. 1B-Scale / LLM Backbones:**
   - **Selected (MVP):** A compact trainable CNN visual encoder (`E_phi` / `E_xi`) trained end-to-end on domain RGB frames (`docs/00_PROJECT_BRIEF.md` §4).
   - **Rejected / Deferred:** Qwen or any LLM inside the per-step control loop, and end-to-end training of 1B-parameter models (`docs/00_PROJECT_BRIEF.md` §4).
   - **Rationale:** Visual grid/open-world benchmarks (`DeterministicToyEnv` `40x40x3`, `MiniGrid` `160x160x3`, `Crafter` `64x64x3`) require fast multi-seed training and low-latency planning rollouts without large pretrained language-model overhead or unverified semantic priors.

2. **Spatial Token Preservation (`[N, D]`) vs. Global Vector Pooling:**
   - **Selected:** Spatial feature tokens `v_t, z_t, z_target_t ∈ R^(N×D)` retained directly in `L_pred` and `L_1step` (`docs/02_MATHEMATICAL_SPEC.md` §2, §4).
   - **Optional Pooled Token:** `g_online = mean_n(z_t[n]) ∈ R^D` used *only* for collapse diagnostics and optional VICReg-style variance/covariance regularization (`docs/02_MATHEMATICAL_SPEC.md` §4), never as a replacement for spatial tokens in dynamics prediction.
   - **Rationale:** A single global pooled vector can discard object/agent spatial positions critical for action-conditioned navigation and key/door interactions.

3. **Latent Feature Prediction vs. Pixel Reconstruction:**
   - **Selected:** Smooth-L1 / Huber regression in normalized latent token space against stop-gradient EMA target `z_target_(t+k) = sg(E_xi(o_(t+k)))` (`docs/02_MATHEMATICAL_SPEC.md` §4).
   - **Rejected:** Pixel reconstruction decoders/losses unless a separate controlled experiment explicitly justifies them (`docs/02_MATHEMATICAL_SPEC.md` §4).

4. **Discrete vs. Continuous Action Adapters:**
   - **M2–M7 (Selected):** Discrete action embedding `A_eta(a_t, e)` indexed by normalized tokens `[0, n)` from runtime-queried `ActionSpaceSpec` (`space_type="Discrete"`, `docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §6–§8).
   - **M8 (Deferred / Separate):** Continuous-action drone control requires a separate normalized continuous `ActionSpaceSpec`, `TransitionRecord.action_native` / `schemas/transition.schema.json` float-array support, a continuous action encoder, and a Gaussian/continuous CEM planner — never reusing the discrete categorical adapter or planner (`docs/02_MATHEMATICAL_SPEC.md` §7, `M2_FINAL_GO_NO_GO_AUDIT.md` §4).

5. **Single Deterministic Predictor (M3–M4) vs. Ensemble Disagreement (M5):**
   - **M3–M4 (Selected):** Single deterministic transition predictor `F_theta`, with epistemic uncertainty weight `lambda_u = 0` (`docs/02_MATHEMATICAL_SPEC.md` §7–§8).
   - **M5 (Deferred):** Independently initialized ensemble of transition heads/models (`U_(t+k)`), calibrated against held-out prediction error before enabling `lambda_u > 0` (`docs/06_IMPLEMENTATION_PLAN.md` M5).

---

## 2. Visual Encoder & Preprocessing (`E_phi`, `E_xi`)

### 2.1 Frame Input & Preprocessing

- **Required contract:** Input observations from `AgentObservation` / `MaskedWindowBatch` are `uint8 [..., H, W, 3]` RGB (`channel_order="RGB"`), with preprocessing metadata versioned via `preprocessing_version` (`docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §5, `docs/06_IMPLEMENTATION_PLAN.md` M2).
- **MiniGrid M2 target resolution:** Default `MiniGridPixelAdapter` renders `160x160x3` RGB (`MiniGrid-DoorKey-5x5-v0`); `ToyEnvAdapter` renders `40x40x3` by default (`grid_size=5, cell_px=8`).
- **`[PROPOSAL — requires approval before freezing]` Preprocessing transform:** Convert `uint8 [0, 255]` to `float32` scaled to `[0.0, 1.0]` (`x / 255.0`), retaining native `160x160` resolution for MiniGrid (or resizing explicitly to `96x96` / `80x80` if throughput profiling on pilot runs requires it, updating `PREPROCESSING_VERSION` accordingly).

### 2.2 Compact CNN Backbone (`E_phi`, `E_xi`)

- **Fixed architectural rule (`02` §2):** `E_phi` and `E_xi` share exact architecture; `E_xi` is initialized via `xi <- phi` and updated solely by EMA (`xi <- tau * xi + (1 - tau) * phi`), never by gradient descent.
- **`[PROPOSAL — requires approval before freezing]` Backbone capacity & spatial grid:**
  - **Stem & stages:** 4 strided convolutional / residual blocks with `GELU` (or `SiLU`) activations and `GroupNorm` (avoiding `BatchNorm` cross-batch leakage across small or masked rollout batches).
  - **Channel widths:** `[32, 64, 128, 128]` (or `[32, 64, 128, 256]` if pilot validation indicates underfitting on MiniGrid `DoorKey`).
  - **Downsampling / spatial token grid `N`:** Total stride `16` on `160x160` RGB yields a `10×10` spatial grid (`N = 100` tokens); adaptive spatial pooling (or stride `8` -> `5×5` for `40x40` toy env, `N = 25`, or fixed adaptive pool to `5×5` / `8×8` across resolutions) can standardize `N` when cross-environment sharing is needed. Exact grid size (`N = 25` vs `N = 64` vs `N = 100`) must be chosen from M2 pilot runs.
  - **Latent dimension `D`:** `D = 128` (pilot option: `64` for fast toy checks, `128` or `256` for MiniGrid).
  - **Feature normalization:** Apply `LayerNorm` over `D` on `z_hat` and `z_target` (or configure explicitly per `docs/02_MATHEMATICAL_SPEC.md` §4) so target and predictor scales remain consistent.

---

## 3. Temporal Context, Projection, Action & Transition Modules (`C_psi`, `P_rho`, `A_eta`, `F_theta`)

### 3.1 Temporal Context Window `K` and Module `C_psi`

- **Fixed contract (`02` §2):** `c_t = C_psi(v_(t-K+1:t), a_(t-K+1:t-1), e)` aggregates the last `K` frames and preceding actions strictly within a single episode (`valid_mask` prevents crossing episode boundaries or reading future frames).
- **`[PROPOSAL — requires approval before freezing]` Context length `K` & architecture:**
  - **Context window `K`:** `K = 4` frames (supporting `K = 1` ablation for single-frame Markovian sanity checks vs `K = 4` for partial observability / velocity cues).
  - **Architecture:** Per-spatial-location causal temporal stack (1D causal convolution or lightweight causal GRU / 2-layer causal self-attention over the `K`-step history with learned temporal positional embeddings and additive/FiLM action conditioning for `a_(t-K+1:t-1)`).

### 3.2 Projection Head `P_rho`

- **Fixed contract (`02` §2):** `z_t = P_rho(c_t) ∈ R^(N×D)`.
- **`[PROPOSAL — requires approval before freezing]` Architecture:** 2-layer token-wise MLP (`Linear(D, D) -> GELU -> Linear(D, D)`) with residual connection and output `LayerNorm`.

### 3.3 Action Encoder `A_eta`

- **Fixed contract (`02` §3, `03` §6):** `u_t = A_eta(a_t, e)` maps discrete action tokens `[0, n)` from `ActionSpaceSpec` into latent conditioning space. When `action_repeat > 1` wrappers are used, duration/repeat must be incorporated consistently.
- **`[PROPOSAL — requires approval before freezing]` Architecture:** Learned `nn.Embedding(n_actions, d_action)` with `d_action = 64` (projected to `D` for transition conditioning), plus optional learned environment embedding `e` when training across multiple tasks and optional embedding/encoding for `action_repeat`.

### 3.4 Action-Conditioned Transition Predictor `F_theta`

- **Fixed contract (`02` §3):** `z_hat_(t+1) = F_theta(z_hat_t, u_t, e)` autoregressively rolled out over horizon `H` using every step's action `a_(t+k)`.
- **`[PROPOSAL — requires approval before freezing]` Architecture:**
  - Residual spatial-mixing block (e.g., 2 depthwise-separable / 3×3 Conv2d residual blocks over reshaped `[B, D, H_feat, W_feat]` or 2-layer Transformer block with 2D spatial positional embeddings over `[B, N, D]`) conditioned on `u_t` via FiLM (`scale(u_t) * h + shift(u_t)`) and/or spatial broadcast addition.
  - Residual parameterization (`z_hat_(t+1) = z_hat_t + Delta_theta(z_hat_t, u_t, e)`) is recommended for pilot comparison against direct prediction, as identity skip connections preserve stationary background tokens while allowing action-conditioned state updates.

---

## 4. Training Schedule & Hyperparameter Defaults

All numeric hyperparameters below are **`[PROPOSAL — requires approval before freezing]`** pending M2/M3 pilot runs on `DeterministicToyEnv` and `MiniGrid-DoorKey-5x5-v0`:

| Parameter | Proposed Pilot Default | Grounding / Notes |
|---|---|---|
| Context window `K` | `4` (ablate `K=1`) `[PROPOSAL]` | Fixed recent-frame window (`00` §4, `02` §2) |
| Rollout horizon `H` | `4` or `5` `[PROPOSAL]` | Short open-loop horizons first (`02` §8) |
| Horizon weights `w_k` | `w_k ∝ 1/k`, normalized to `sum_k w_k = 1` | Explicitly specified example in `02` §4 (stored in config) |
| `L_1step_weight` | `0.5` (or `1.0` warmup -> `0.0`) `[PROPOSAL]` | Optional early stability (`02` §4) |
| Huber `delta` | `1.0` `[PROPOSAL]` | Smooth-L1/Huber objective (`02` §4) |
| EMA decay `tau` | `0.99` -> `0.999` cosine (or `0.996` fixed) `[PROPOSAL]` | `tau` close to 1, logged with schedule (`02` §2) |
| VICReg `gamma`, `lambda_var`, `lambda_cov` | `gamma=1.0`, pilot `lambda_var=0.05`, `lambda_cov=0.01` + `0.0` ablation `[PROPOSAL]` | Applied to `g_online` only; keep no-regularizer ablation (`02` §4) |
| Optimizer | `AdamW` (`lr=3e-4`, `weight_decay=1e-4`) `[PROPOSAL]` | Standard optimization; log in config |
| Gradient clipping | Global norm `1.0` `[PROPOSAL]` | Finite-gradient stability (`02` §10) |
| Batch size | `32` or `64` windows `[PROPOSAL]` | Bounded by GPU/CPU memory (`MaskedWindowBatch`) |
| M4+ discount `gamma_rl` | `0.99` `[PROPOSAL]` | Used in `G_t^(n)` and `J(A)` (`02` §6–§7) |
| M4+ `n`-step return `n` | `5` `[PROPOSAL]` | Truncation-aware `G_t^(n)` (`02` §6) |

---

## 5. Explicit Limitations & Deferred Capabilities

1. **No LLM or 1B-scale model in step loop:** Language-model policies/world models (including Qwen) are deferred out of the MVP (`00` §4).
2. **No pixel reconstruction loss:** Latent-space prediction is the primary objective; pixel decoders are excluded unless a separate ablation demonstrates necessity (`02` §4).
3. **Discrete-only action spaces in M2–M3:** `ActionSpaceSpec`, `TransitionRecord`, and `schemas/transition.schema.json` currently validate discrete integer actions only. Continuous drone actions remain deferred to M8 (`06` M8, `M2_FINAL_GO_NO_GO_AUDIT.md` §4).
4. **No object slots or explicit causal graphs in M2–M5:** Object-centric mechanics discovery begins only at M6 (`06` M6).
5. **No uncalibrated uncertainty penalties:** Single-model prediction error must not be treated as epistemic uncertainty; `lambda_u = 0` until M5 ensemble calibration (`02` §7–§8).
6. **Multi-resolution sharing limitation:** `EpisodeReplayStore` rejects mixed observation resolutions within a single `MaskedWindowBatch` (`_assert_uniform_resolution`); cross-environment training across different native resolutions (e.g., `40x40` toy vs `160x160` MiniGrid vs `64x64` Crafter) requires either per-environment batching or an explicitly versioned resize transform in `preprocessing_version`.
