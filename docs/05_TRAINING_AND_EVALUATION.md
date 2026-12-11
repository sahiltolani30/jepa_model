# 05 — Training and Evaluation Protocol

This document defines the training objectives, anti-collapse diagnostics, data-split isolation, baselines, and evaluation protocols for ACWL, grounded in `docs/00_PROJECT_BRIEF.md` (§3, §5, §6), `docs/02_MATHEMATICAL_SPEC.md` (§4–§10), `docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` (§5, §10), and `docs/06_IMPLEMENTATION_PLAN.md` (`M2`–`M8`).

Items not specified in `00`, `02`, `03`, or `06` are marked **`[PROPOSAL — requires approval before freezing]`**. Per `docs/00_PROJECT_BRIEF.md` §6, numeric pass thresholds must be selected from a pilot run and frozen before final evaluation — never invented as arbitrary constants in code.

---

## 1. Training Data Isolation & Windowing Contract

### 1.1 Episode-Level Train / Validation / Test Separation

- **Composite episode identity:** Every logical episode in `EpisodeReplayStore` is uniquely identified by:
  $$\text{EpisodeKey} = (\texttt{env\_id}, \texttt{run\_id}, \texttt{episode\_id})$$
  Because `RolloutCollector` numbers `episode_id` from `0` per `run_id`, train/validation splits **must** scope by `(env_id, run_id, episode_id)` rather than bare integer `episode_id` across multi-run or multi-environment stores (`M2_FINAL_GO_NO_GO_AUDIT.md` §5).
- **Disjoint splitting API:**
  - Use `EpisodeReplayStore.train_val_episode_key_split(val_fraction=..., seed=..., env_id=..., run_id=...)` (or single-stream `train_val_episode_split` strictly when scoped to a single `(env_id, run_id)` stream) to obtain disjoint train and validation sets.
  - Pass `episode_keys` / `exclude_episode_keys` (or single-stream `episode_ids` / `exclude_episode_ids`) to `valid_window_starts`, `sample_windows`, `sample_masked_windows`, and `iter_transitions`.
  - Verify **zero `EpisodeKey` overlap** between train and validation/held-out evaluation batches (`docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §10).
- **Held-out layout / test-set hygiene (`00` §3, `07` §4):**
  - Do not tune hyperparameters or select thresholds on held-out test episodes or held-out layouts/rule variants.
  - Keep pilot/validation splits distinct from the final evaluation seed/layout split, and never alter evaluation splits after inspecting test results.

### 1.2 Non-Crossing Masked Windows & Boundary Semantics

- **Non-crossing chains:** `EpisodeReplayStore` sorts each `(env_id, run_id, episode_id)` stream by `step_id` and breaks chains at missing-`step_id` gaps, `terminated=True`, `truncated=True`, and `next_obs_frame_id != obs_frame_id`. Training windows never cross episode boundaries (`docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §5).
- **`MaskedWindow` / `MaskedWindowBatch` masking:**
  - Right-padded tail positions have `valid_mask=False`, `step_ids=-1`, zeroed observations/actions/rewards, and `terminated=False`, `truncated=False`.
  - Losses and rollout steps must multiply/reduce strictly over `valid_mask == True` positions (and never treat right-padded `0` actions or frames as real transitions).
  - Note on `sampling_mode`: under `"full_or_episode_start"` (default), terminal/truncated transitions in chains with length `L >= W` appear at window tail positions rather than `t = 0`, so losses (and M4+ reward/termination heads) must aggregate over all `valid_mask` positions or use `"episode_uniform_all_starts"` when `t = 0` coverage of terminal transitions is required (`README.md`).
- **`terminated` vs. `truncated` distinction:**
  - Never relabel `truncated=True` (time-limit expiration) as `terminated=True` (true MDP terminal state) (`docs/02_MATHEMATICAL_SPEC.md` §5–§6).
  - Replay chains end at either boundary, but value bootstrapping (`M4+`) uses `terminated` (`1 - term`) as the survival mask and stops at truncation to bootstrap from the final pre-reset observation without crossing into the next episode.
- **Action repeat alignment:** When `action_repeat > 1`, preserve per-step `action_repeats` from `MaskedWindowBatch` and keep the prediction time unit consistent (`docs/02_MATHEMATICAL_SPEC.md` §3).
- **Strict observation isolation:** Default training loaders must pass only `AgentObservation`-equivalent pixel inputs (`obs_rgb`, `next_obs_rgb`, and `goal`/`goals` only when `include_goal=True`) and normalized `action_tokens` — never `PrivilegedDiagnostics` (`docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §3).

---

## 2. World-Model Training Objective (M2–M3)

Per `docs/02_MATHEMATICAL_SPEC.md` §2–§4:

### 2.1 Multi-Step Free-Running Latent Prediction Loss (`L_pred`)

Given context encoding `z_t = P_rho(C_psi(v_(t-K+1:t), a_(t-K+1:t-1), e)) ∈ R^(N×D)` and rollout horizon `H`:
1. Initialize `z_hat_t = z_t`.
2. For `k = 0, ..., H - 1`, step autoregressively using the actual action at each step:
   $$\hat{z}_{t+k+1} = F_\theta(\hat{z}_{t+k}, A_\eta(a_{t+k}, e), e)$$
3. Compute stop-gradient targets from the EMA target encoder:
   $$z^{\text{target}}_{t+k} = \text{sg}(E_\xi(o_{t+k}))$$
4. Normalize predictor outputs and target features consistently (e.g., `LayerNorm` or configured feature normalization), then compute Huber / smooth-L1 loss over valid spatial tokens and valid batch items:
   $$L_{\text{pred}} = \sum_{k=1}^{H} w_k \cdot \text{mean}\big[\text{Huber}(\hat{z}_{t+k}, \text{sg}(z^{\text{target}}_{t+k}))\big]$$
   where horizon weights `w_k` are configured (initially `w_k ∝ 1/k`, normalized so `sum_(k=1..H) w_k = 1`).
5. **Mandatory free-running rollout:** `L_pred` must execute open-loop multi-step rollouts over `H` using predicted `z_hat_(t+k)`; teacher forcing alone does not test planner rollouts (`docs/02_MATHEMATICAL_SPEC.md` §4).

### 2.2 Optional Teacher-Forced One-Step Term (`L_1step`)

During early training for stability (`docs/02_MATHEMATICAL_SPEC.md` §4):
$$L_{\text{1step}} = \text{Huber}\big(F_\theta(z_t, A_\eta(a_t, e), e), \text{sg}(z^{\text{target}}_{t+1})\big)$$
combined with configured weight `L_1step_weight >= 0`. Log `L_1step` and `L_pred` (as well as per-horizon `k = 1..H` losses) separately (`docs/06_IMPLEMENTATION_PLAN.md` M3).

### 2.3 Optional VICReg-Style Collapse Regularization (`L_repr_reg`)

On the pooled **online** representation `g_online = mean_n(z_t[n]) ∈ R^D` (with gradients enabled — **never** computed only on stop-gradient targets `z_target`):
$$L_{\text{var}} = \text{mean}_j \max\big(0, \gamma - \text{std}_B(g_{\text{online}}[:, j])\big)^2$$
$$L_{\text{cov}} = \frac{1}{D} \sum_{i \neq j} \text{Cov}_B(g_{\text{online}})_{i,j}^2$$
$$L_{\text{repr\_reg}} = \lambda_{\text{var}} L_{\text{var}} + \lambda_{\text{cov}} L_{\text{cov}}$$
Tune `lambda_var`, `lambda_cov` on validation data and retain the **no-regularizer ablation** (`lambda_var = lambda_cov = 0`) (`docs/02_MATHEMATICAL_SPEC.md` §4).

### 2.4 Total World-Model Loss & EMA Update

$$L_{\text{world}} = L_{\text{pred}} + L_{\text{1step\_weight}} \cdot L_{\text{1step}} + L_{\text{repr\_reg}}$$
- **Forbidden unless separately justified:** Pixel reconstruction losses (`docs/02_MATHEMATICAL_SPEC.md` §4).
- **Target update:** After each optimizer step on `(phi, psi, rho, eta, theta)`, update target parameters strictly via EMA:
  $$\xi \leftarrow \tau \xi + (1 - \tau) \phi$$
  logging `tau` and any `tau` schedule (`docs/02_MATHEMATICAL_SPEC.md` §2).

---

## 3. Anti-Collapse & Numerical Diagnostics

Because cosine/EMA losses do not mathematically guarantee against representation collapse (`docs/02_MATHEMATICAL_SPEC.md` §4), every M2/M3 training and validation run must log:

1. **Per-dimension standard deviation** of `g_online` across the batch (`min`, `median`, `mean`, fraction of near-zero dimensions).
2. **Off-diagonal covariance / correlation** (`L_cov` and mean/max `|Corr_B(g_online)_(i,j)|` for `i != j`).
3. **Effective rank / singular-value spectrum** of centered batch representations `g_online` (detecting dimensional collapse even when marginal variances look healthy).
4. **Predictor and target feature norms** (`||z_hat||_2`, `||z_t||_2`, `||z_target||_2` per token) to catch scale drift or norm collapse.
5. **Temporal and cross-observation variance:** Variance across timesteps within an episode (ensuring representations change when observations/actions change) and across distinct observations in a batch.

### Mandatory Numerical & Gradient Sanity Tests (`02` §10, `06` M2/M3)

- Explicit shape and dtype assertions on every tensor path.
- Finite loss (`not NaN / Inf`) and finite gradients at initialization and after synthetic training steps.
- EMA update moves `xi` toward `phi` and leaves `E_xi` parameters with `requires_grad=False` / zero gradient.
- Gradient reaches `E_phi`, `C_psi`, `P_rho`, `A_eta`, and `F_theta`; zero gradient reaches `E_xi` through `z_target`.
- Action-order sensitivity test (`02` §10, `06` M3): permuting or reordering actions in a multi-step rollout changes `z_hat_(t+k)` on action-sensitive tasks.
- Synthetic deterministic environment learnability: `DeterministicToyEnv` (`ToyEnvAdapter`) deterministic transitions must be learned reliably by the predictor (`02` §10).

---

## 4. M4+ Reward, Termination, and Value Training Objectives

These objectives apply starting in **M4** (`docs/02_MATHEMATICAL_SPEC.md` §5–§6, `docs/06_IMPLEMENTATION_PLAN.md` M4) and are excluded from M2–M3:

1. **Reward Head (`R_omega`):**
   $$\hat{r}_t = R_\omega(z_t, u_t), \qquad L_{\text{reward}} = \text{Huber}(\hat{r}_t, r_t)$$
2. **True-Termination Head (`T_chi`):**
   $$p_{\text{term}, t} = \sigma(T_\chi(z_t, u_t)), \qquad L_{\text{term}} = \text{BCE}(p_{\text{term}, t}, \text{term}_t)$$
   Trained strictly against true MDP `terminated` (`term_t`), **never** `truncated` (`trunc_t`).
3. **Value Head (`V_omega`) & Target Network (`V_target`):**
   $$V_{\text{hat}, t} = V_\omega(z_t, g, e)$$
   (omitting `g` when the task has no varying goal). Trained against `n`-step or lambda returns built from real trajectory rewards. For a fixed `n`-step segment with `s_0 = 1` and `s_(j+1) = s_j * (1 - term_(t+j))`:
   $$G_t^{(n)} = \sum_{j=0}^{n-1} \gamma^j s_j r_{t+j} + \gamma^n s_n V_{\text{target}}(z_{t+n}, g, e)$$
   - If `terminated=True` occurs before `n` steps, `s_j` zeroes all subsequent rewards and the bootstrap term.
   - If `truncated=True` occurs first, end the segment at the actual collected steps and bootstrap from the final pre-reset observation when task semantics permit — **never** bootstrap using the first observation of the next episode (`docs/02_MATHEMATICAL_SPEC.md` §6).
   - Compare value calibration against a simple reward-mean baseline.

---

## 5. Baselines, Hypotheses, and Evaluation Metrics

All evaluation must map directly to the falsifiable hypotheses in `docs/00_PROJECT_BRIEF.md` §3 and gates in `docs/06_IMPLEMENTATION_PLAN.md`:

| Milestone / Hypothesis | Required Baselines / Controls | Metrics Reported |
|---|---|---|
| **M3 / H1** (Action-conditioned latent prediction) | 1. **Persistence baseline**: `z_hat_(t+k) = z_t`<br>2. **Action-shuffled baseline**: evaluate trained `F_theta` with actions shuffled across time/batch on held-out episodes<br>3. **Action-order sensitivity test**: compare rollout outputs under reordered action sequences | Per-horizon (`k = 1..H`) and aggregate `L_pred` & `L_1step` on held-out episodes; persistence vs. action-shuffled vs. true-action error gap; collapse diagnostics (§3) |
| **M4 / H4** (Reward/value & planning utility) | 1. **Reward-mean baseline** (value/reward calibration)<br>2. **Random policy** (`RandomAgent`) under matched environment-step budget<br>3. **PPO baseline** under matched environment-step budget | Held-out `L_reward`, `L_term`, value calibration error; task return and success rate; predicted vs. actual planner trajectory returns |
| **M5** (CEM & uncertainty) | M4 Random-Shooting planner; uncalibrated (`lambda_u = 0`) vs. calibrated ensemble (`U`) | Calibration curve of ensemble disagreement `U` vs. held-out prediction error; finite normalized CEM updates; task return |
| **M6 / H2** (Mechanic discovery) | **No-object-module ablation**; correlational vs. causal intervention baseline | Held-out slot tracking stability, relation prediction metrics, controlled intervention accuracy (without privileged input at test time) |
| **M7 / H3** (Crafter & transfer) | **Matched from-scratch target agent** vs. source-pretrained agent under equal target interaction budgets | **Crafter official 22 achievement success rates and geometric-mean score** (not cumulative reward alone); sample-efficiency curves |
| **M8** (Atari & Drone stretch) | Matched from-scratch domain baselines; continuous vs. pixel-only controls | Documented wrapper settings; continuous MPC tracking/return; cross-domain transfer reported only if matched baseline supports it |

### Reproducibility & Threshold Policy

- **Multi-seed evaluation:** Run experiments across multiple seeds (`seed_everything`, saving `SeedState`, `ExperimentConfig`, `git_revision`, and `run_metadata.json` via `acwl.logging_utils`). `[PROPOSAL — requires approval before freezing]`: Use at least `3` seeds for M3/M4 pilot and milestone checks, and `>= 5` seeds for final hypothesis claims (`H1`–`H4`).
- **Pilot-derived frozen thresholds (`00` §6):** Select quantitative acceptance thresholds from a pilot run on validation data and freeze them prior to final held-out evaluation. Do not hardcode arbitrary pass percentages in code or tests (`docs/00_PROJECT_BRIEF.md` §6).
- **Exploration bonus separation (`02` §7):** If an intrinsic exploration bonus (`eta * sum gamma^k b_novelty(z_hat_(t+k))`) is ever evaluated, log and report it separately; never mix intrinsic reward into official benchmark task return.
- **Negative results (`00` §3, `07` §4):** A failed hypothesis or baseline beating the proposed model is a valid scientific result and must be preserved and reported honestly.

---

## 6. Explicit Limitations & Deferred Capabilities

1. **Random-rollout state coverage in M2–M3:** M0/M1 replay data comes from `RandomAgent` rollouts; states unreachable by uniform random policies (e.g., unlocking doors in deeper MiniGrid tasks) will be under-represented until planner/RL-guided collection in M4+.
2. **Offline vs. online distribution shift:** M3 open-loop rollout accuracy on random replay does not guarantee closed-loop planning success in M4 without verifying model exploitation (`docs/02_MATHEMATICAL_SPEC.md` §8).
3. **Diagnostic-only privileged labels:** `PrivilegedDiagnostics` is excluded from default training loaders (`docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §3). Any auxiliary privileged-label experiment (e.g., probing or M6 diagnostic setup) must be explicitly named and ablated against the pixel-only model.
4. **Deferred capabilities:** M4+ heads (`R_omega`, `T_chi`, `V_omega`), M4/M5 MPC planners, M6 object/causal mechanic discovery, M7 Crafter transfer, and M8 Atari/continuous drone control are not active in M2–M3 training/evaluation runs.
