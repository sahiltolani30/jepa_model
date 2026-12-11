# M2 Implementation Report — Core Visual World Model, Sequence Dataset, and Training Pipeline

**Branch:** `feat/m2-core-world-model`  
**Code Commit:** `0f65094dd412a6cd37d7cde52177d8af81392a68`  
**Milestone Scope:** M2 core pixel-only JEPA-style latent world model (`E_phi`, `C_psi`, `P_rho`, `E_xi`, `A_eta`, `F_theta`), causal sequence dataset, EMA/loss/diagnostics/checkpointing infrastructure, configuration schema, MiniGrid baseline experiment runner, and unit/integration tests.

---

## 1. Architecture Summary

The M2 world-model core lives under `src/acwl/models/` and `src/acwl/training/` and preserves the strict pixel-only observation boundary (`AgentObservation.rgb` `uint8 [H, W, 3]`, zero `PrivilegedDiagnostics` inputs):

1. **Frame Preprocessing & Online Encoder (`E_phi`, `src/acwl/models/encoder.py`):**
   - `preprocess_rgb_frames` validates `torch.uint8` tensors of rank 4 (`[B, H, W, 3]`) or rank 5 (`[B, T, H, W, 3]`), permutes to channel-first (`[..., 3, H, W]`), and scales to contiguous `torch.float32` in `[0.0, 1.0]`.
   - `PixelEncoder` applies 4 strided convolutional blocks (`Conv2d(kernel_size=4, stride=2, padding=1, bias=False)` -> `GroupNorm` -> `GELU`) with default `channels=(32, 64, 128, 128)` (total spatial stride 16). `BatchNorm` is never used, preventing cross-batch leakage. Group counts are resolved via `_resolve_group_count(out_ch, num_groups=8)`. An optional `AdaptiveAvgPool2d` (`target_grid_size`) precedes a `1x1` `Conv2d` projection to `latent_dim=128`, spatial flattening to `[B, N, D]`, and output `LayerNorm(latent_dim)`.
2. **Causal Temporal Context & Projection Head (`C_psi`, `P_rho`, `src/acwl/models/encoder.py`):**
   - `TemporalContextModule` aggregates a causal context window `[B, K, N, D]` (or `[B, N, D]` treated as `K=1`) strictly within episode boundaries. Masked left-padded positions (`context_mask == False`) are zeroed before adding learned temporal positional embeddings (`pos_embed[:, -K:]`) and linearly projected previous action embeddings (`prev_action_embeds` gated by `mask[:, :-1] & mask[:, 1:]`).
   - Multi-head attention (`num_heads=4`, `max_context_length=32`) queries **only** at the final causal anchor index `t = K - 1` across valid keys `0..K-1`, adds a residual from `v_seq[:, -1]`, and passes through `ProjectionHead` (`Linear(D, H_dim) -> GELU -> Linear(H_dim, D)` with residual connection + `LayerNorm(D)`).
3. **Action Encoder (`A_eta`, `src/acwl/models/action_encoder.py`):**
   - `ActionEncoder` validates integer action tokens (`uint8`, `int8`, `int16`, `int32`, `int64`; rejects bool/float/complex) in `[0, num_actions)` on valid positions. `from_action_space_spec(spec)` queries `ActionSpaceSpec.n` dynamically at runtime.
   - Embeds tokens via `nn.Embedding(num_actions, embed_dim=64)` and projects through `Linear(64, 128) -> GELU -> Linear(128, 128)`.
   - When `action_agnostic=True`, `ActionEncoder` ignores `action_tokens` IDs and projects a learned action-independent `agnostic_embed` parameter (`[embed_dim]`) expanded to `[..., out_dim]`, preserving identical parameter counts (`1,119,616`) for matched-capacity baseline comparisons.
4. **Action-Conditioned Latent Transition Predictor (`F_theta`, `src/acwl/models/dynamics.py`):**
   - `ActionConditionedPredictor.step` applies `LayerNorm`, optional `3x3` depthwise spatial mixing (`Conv2d(latent_dim, latent_dim, kernel_size=3, padding=1, groups=latent_dim)` when `grid_shape=(H_feat, W_feat)` with `H_feat * W_feat == N`), FiLM modulation `h * (1 + gamma) + beta` from `action_embed`, and a 2-layer token MLP residual (`z_hat + delta`).
   - `ActionConditionedPredictor.rollout` runs open-loop autoregressively for `k = 0..H-1`, feeding predicted `z_hat` from step `k` into step `k+1` together with `action_embeds[:, k]`.
5. **Composite World Model & Stop-Gradient EMA Target (`E_xi`, `src/acwl/models/world_model.py`, `src/acwl/training/ema.py`):**
   - `WorldModel` constructs `target_encoder = copy.deepcopy(online_encoder)` with `requires_grad_(False)` and `.eval()`, overriding `WorldModel.train(mode)` so `target_encoder` always stays in `.eval()` with `requires_grad=False`.
   - `encode_target` executes under `torch.no_grad()` and `.detach()`es target latents. `online_parameters()` excludes `target_encoder.*`, and `assert_target_isolated()` verifies eval mode, `requires_grad=False`, `grad is None`, and disjoint parameter storage.

---

## 2. Mathematical Formulation Implemented

- **Frame & Context Encoding:**
  - $v_t = E_\phi(o_t) \in \mathbb{R}^{N \times D}$
  - $z_t = P_\rho(C_\psi(v_{t-K+1:t}, a_{t-K+1:t-1}, m^{\text{ctx}}_{t-K+1:t})) \in \mathbb{R}^{N \times D}$
- **Target Encoding & EMA Update (`src/acwl/training/ema.py`, `WorldModel.ema_update`):**
  - $z^{\text{target}}_{t+k} = \text{sg}(E_\xi(o_{t+k})) \in \mathbb{R}^{N \times D}$
  - After each optimizer step, floating parameters and floating buffers update via $\xi \leftarrow \tau \xi + (1 - \tau)\phi$ (`tau = 0.996` default) under `torch.no_grad()`, while non-floating buffers are copied directly.
- **Autoregressive Latent Rollout:**
  - $\hat{z}_t = z_t$, and for $k = 0, \dots, H - 1$: $\hat{z}_{t+k+1} = F_\theta(\hat{z}_{t+k}, A_\eta(a_{t+k}))$.
- **Horizon-Weighted Masked Huber Prediction Loss (`src/acwl/training/losses.py`):**
  - Defensively detaches `target_latents`. When `normalize_features=True`, applies `F.layer_norm(..., (D,))` independently to `pred_latents` and detached `target_latents`.
  - Computes elementwise Smooth-L1/Huber loss `F.smooth_l1_loss(pred, target, reduction="none", beta=delta)` over `[B, H, N, D]`, then averages over spatial tokens and latent dimensions `[N, D]` to produce per-`(b, h)` losses of shape `[B, H]`.
  - Computes masked batch mean per horizon $h$ where `valid_counts[h] > 0`, and aggregates over active horizons normalized by active weights:
    $$L_{\text{pred}} = \frac{\sum_{h:\, c_h > 0} w_h \cdot L_h}{\sum_{h:\, c_h > 0} w_h}, \qquad w_h \propto \frac{1}{h + 1} \text{ (when } \texttt{horizon\_weights=None}\text{)}$$
  - One-step term `L_1step` (`one_step_weight=0.5`) defaults to `L_{h=0}` (`F_theta(z_t, u_t)` vs `sg(z_target_{t+1})`) or uses explicit `one_step_pred_latents` if supplied.
- **VICReg Collapse Regularizer (`vicreg_collapse_regularizer`):**
  - Computed strictly on pooled **online** context latents $g_{\text{online}} = \frac{1}{N}\sum_{n=1}^{N} z_t[:, n, :] \in \mathbb{R}^{B \times D}$ with gradients preserved (returning `0` when $B < 2$ or both lambdas are `0`):
    $$\sigma_j = \sqrt{\text{Var}_B(g_{\text{online}}[:, j]) + \epsilon}, \qquad L_{\text{var}} = \frac{1}{D}\sum_{j=1}^{D}\max(0, \gamma - \sigma_j)^2$$
    $$\text{Cov}_B = \frac{g_{\text{centered}}^\top g_{\text{centered}}}{B - 1}, \qquad L_{\text{cov}} = \frac{1}{D}\sum_{i \neq j} (\text{Cov}_B)_{i,j}^2$$
    $$L_{\text{repr\_reg}} = \lambda_{\text{var}} L_{\text{var}} + \lambda_{\text{cov}} L_{\text{cov}}$$
- **Total World-Model Loss:**
  $$L_{\text{world}} = L_{\text{pred}} + \texttt{one\_step\_weight} \cdot L_{\text{1step}} + L_{\text{repr\_reg}}$$

---

## 3. Tensor Shape Documentation

| Component / Tensor | MiniGrid (`160x160x3`, `K=4`, `H=4`, `D=128`) | ToyEnv (`40x40x3`, `K=1` or `K=4`, `D=128`) | Dtype |
|---|---|---|---|
| `context_obs` | `[B, 4, 160, 160, 3]` | `[B, K, 40, 40, 3]` | `torch.uint8` |
| `preprocess_rgb_frames(obs)` | `[B, 3, 160, 160]` or `[B, K, 3, 160, 160]` | `[B, 3, 40, 40]` or `[B, K, 3, 40, 40]` | `torch.float32` |
| `PixelEncoder.grid_shape(H, W)` | `(10, 10)` (`N = 100`) | `(2, 2)` (`N = 4`) | `tuple[int, int]` |
| `PixelEncoder(obs)` (`v_t`) | `[B, 100, 128]` | `[B, 4, 128]` | `torch.float32` |
| `context_actions` | `[B, 3]` | `[B, max(K - 1, 0)]` (`[B, 0]` for `K=1`) | `torch.int64` |
| `context_mask` | `[B, 4]` | `[B, K]` | `torch.bool` |
| `z_context` (`z_t`) | `[B, 100, 128]` | `[B, 4, 128]` | `torch.float32` |
| `rollout_actions` | `[B, 4]` | `[B, H]` | `torch.int64` |
| `action_embeds` (`u_{t:t+H-1}`) | `[B, 4, 128]` | `[B, H, 128]` | `torch.float32` |
| `pred_latents` (`z_hat_{t+1:t+H}`) | `[B, 4, 100, 128]` | `[B, H, 4, 128]` | `torch.float32` |
| `target_obs` | `[B, 4, 160, 160, 3]` | `[B, H, 40, 40, 3]` | `torch.uint8` |
| `target_latents` | `[B, 4, 100, 128]` | `[B, H, 4, 128]` | `torch.float32` |
| `valid_mask`, `terminated`, `truncated` | `[B, 4]` | `[B, H]` | `torch.bool` |
| `step_ids` | `[B, 4]` | `[B, H]` | `torch.int64` |

---

## 4. Created and Modified Files

Commit `0f65094dd412a6cd37d7cde52177d8af81392a68` contains 19 files (2 modified, 17 created), plus this report:

- **Modified:**
  - `pyproject.toml` (added `"torch==2.15.0"` to `project.dependencies`)
  - `src/acwl/config.py` (preserved `EnvConfig`, `RolloutConfig`, `ExperimentConfig`, `load_config`; added `M2ModelConfig`, `M2LossConfig`, `M2TrainingConfig`, `M2ExperimentConfig`, `load_m2_config`)
- **Created:**
  - `configs/m2_minigrid.yaml`
  - `src/acwl/models/__init__.py`
  - `src/acwl/models/encoder.py`
  - `src/acwl/models/action_encoder.py`
  - `src/acwl/models/dynamics.py`
  - `src/acwl/models/world_model.py`
  - `src/acwl/training/__init__.py`
  - `src/acwl/training/ema.py`
  - `src/acwl/training/losses.py`
  - `src/acwl/training/metrics.py`
  - `src/acwl/training/dataset.py`
  - `src/acwl/training/checkpoint.py`
  - `src/acwl/training/trainer.py`
  - `src/acwl/training/experiment.py`
  - `tests/test_m2_models.py`
  - `tests/test_m2_training.py`
  - `tests/test_m2_integration.py`
- **Created for documentation:**
  - `M2_IMPLEMENTATION_REPORT.md`

---

## 5. Training Configuration (`configs/m2_minigrid.yaml`)

All numeric defaults below are marked `# PROVISIONAL` (`[PROPOSAL]` per `docs/04_MODEL_SELECTION.md` and `docs/05_TRAINING_AND_EVALUATION.md`) pending pilot validation tuning before freezing:

- **Environment:** `backend=minigrid`, `env_id=MiniGrid-DoorKey-5x5-v0`, `max_steps=100`, `include_goal=false`, `collect_diagnostics=false`, `action_repeat=1`.
- **Model (`M2ModelConfig`):** `channels=[32, 64, 128, 128]`, `latent_dim=128`, `predictor_hidden_dim=128`, `action_embed_dim=64`, `context_length=4`, `include_goal=false`, `action_agnostic=false`, `normalize_features=true`, `target_grid_size=null`.
- **Loss (`M2LossConfig`):** `prediction_horizon=4`, `horizon_weights=null` (normalized $1/k$), `huber_delta=1.0`, `one_step_weight=0.5`, `lambda_var=0.05`, `lambda_cov=0.01`, `variance_gamma=1.0`.
- **Training (`M2TrainingConfig`):** `batch_size=32`, `learning_rate=0.0003`, `weight_decay=0.0001`, `ema_decay=0.996`, `optimizer=adamw`, `grad_clip_norm=1.0`, `num_steps=100`, `val_every=20`, `checkpoint_every=50`, `val_fraction=0.2`, `seed=42`, `device=cpu`, `replay_dir=runs/m2_minigrid/replay`, `output_dir=runs/m2_minigrid`, `collect_episodes=16`, `preprocessing_version=rgb_float01_v1`.

---

## 6. Unit Test Results

Executed full test suite with warnings treated as errors:

```bash
.venv/bin/pytest -v -W error
```

Observed output: **`80 passed in 3.95s`** (0 failed, 0 skipped):
- `tests/test_collector_and_storage.py`: 19 passed
- `tests/test_contracts.py`: 16 passed
- `tests/test_leakage_audit.py`: 6 passed
- `tests/test_m2_integration.py`: 4 passed
- `tests/test_m2_models.py`: 7 passed (`.venv/bin/pytest -v -W error tests/test_m2_models.py` -> `7 passed in 0.99s`)
- `tests/test_m2_training.py`: 9 passed (`.venv/bin/pytest -v -W error tests/test_m2_training.py` -> `9 passed in 1.05s`)
- `tests/test_minigrid_adapter.py`: 13 passed
- `tests/test_toy_env.py`: 6 passed

---

## 7. Integration Test Results

Executed integration and contract tests with `-W error`:

```bash
.venv/bin/pytest -v -W error tests/test_m2_integration.py tests/test_contracts.py
```

Observed output: **`20 passed in 3.91s`**. `tests/test_m2_integration.py` verifies:
1. `test_load_m2_minigrid_config`: validates all fields and defaults of `configs/m2_minigrid.yaml`.
2. `test_invalid_m2_config_rejection`: verifies rejection of booleans, out-of-range/negative numbers, `NaN`/`Inf`, horizon-weight length mismatches, and mismatched top-level vs. training seeds.
3. `test_m2_minigrid_end_to_end_smoke`: runs MiniGrid-DoorKey-5x5-v0 collection -> disjoint `EpisodeKey` split -> training -> held-out evaluation across all 4 conditions -> `max_abs_diff == 0.0` checkpoint reload verification -> `run_metadata.json` / `experiment_results.json` persistence.
4. `test_m2_experiment_cli_reuses_existing_replay`: verifies deterministic CLI reuse of existing `replay_dir` and `--force-recollect` overwrite on existing `replay_dir`.

---

## 8. CPU Smoke-Test Command

Reproducible temporary-directory CPU CLI smoke command executed against `MiniGrid-DoorKey-5x5-v0`:

```bash
mkdir -p /tmp/m2_smoke_demo && cat <<'EOF' > /tmp/m2_smoke_demo/smoke.yaml
experiment_name: m2_minigrid_smoke_cli
milestone: M2
seed: 42
env:
  backend: minigrid
  env_id: MiniGrid-DoorKey-5x5-v0
  max_steps: 12
  include_goal: false
  collect_diagnostics: false
  action_repeat: 1
model:
  channels: [8, 16, 32, 32]
  latent_dim: 32
  predictor_hidden_dim: 32
  action_embed_dim: 16
  context_length: 2
loss:
  prediction_horizon: 2
training:
  batch_size: 4
  num_steps: 3
  val_every: 2
  checkpoint_every: 3
  val_fraction: 0.2
  replay_dir: /tmp/m2_smoke_demo/replay
  output_dir: /tmp/m2_smoke_demo/out
  collect_episodes: 5
EOF
.venv/bin/python -m acwl.training.experiment --config /tmp/m2_smoke_demo/smoke.yaml --force-recollect
```

Observed CLI output:
```text
2026-12-11 13:02:51,573 | INFO | acwl.m2_minigrid_smoke_cli | M2 experiment complete | val_loss random=0.1329 cond=0.0900 agnostic=0.0901 shuffled=0.0900 | ckpt_max_abs_diff=0.0e+00
```

Full-scale default config CLI invocation:
```bash
.venv/bin/python -m acwl.training.experiment --config configs/m2_minigrid.yaml
```

---

## 9. Training and Validation Results (`configs/m2_minigrid.yaml`, 100 CPU Steps)

From the independent verifier's full `configs/m2_minigrid.yaml` CPU baseline CLI run on `MiniGrid-DoorKey-5x5-v0` (16 random-policy episodes, deterministic `13 train / 3 val` `EpisodeKey` split, `1,119,616` parameters, `batch_size=32`, `100` steps, `elapsed=426.65s`, board message `#65`):

- **Training loss (`action_conditioned`):** `0.284908` (step 1) -> `0.081245` (step 100); (`action_agnostic` final: `0.082749`).
- **Held-out validation loss (`action_conditioned`):** `val_loss = 0.020151`, `val_1step_loss = 0.015469`.
- **Per-horizon held-out validation losses (`action_conditioned`):**
  - `val_loss_h1`: `0.015469`
  - `val_loss_h2`: `0.021353`
  - `val_loss_h3`: `0.025830`
  - `val_loss_h4`: `0.028898`
- **Collapse diagnostics (`action_conditioned` on held-out val):**
  - `effective_rank`: `17.974`
  - `latent_std_mean`: `0.06086`
  - `val_collapse_warning_count`: `0.0` (zero collapse alerts).

---

## 10. Baseline Comparison Results (Matched Held-Out Validation Set)

| Condition | Held-Out `val_loss` | `val_1step_loss` | `effective_rank` | `latent_std_mean` | `collapse_warning_count` |
|---|---|---|---|---|---|
| `random_init` (0 steps) | `0.182539` | `0.113179` | `24.354` | `0.03819` | `0.0` |
| `action_conditioned` (100 steps, `action_agnostic=False`) | `0.020151` | `0.015469` | `17.974` | `0.06086` | `0.0` |
| `action_agnostic` (100 steps, `action_agnostic=True`, same seed/capacity) | `0.019811` | `0.014748` | `14.030` | `0.04054` | `0.0` |
| `action_shuffled` (trained `action_conditioned` evaluated with `shuffle_actions=True`) | `0.020209` | `0.015515` | `17.974` | `0.06086` | `0.0` |

**Scientific interpretation (reported without omission):**
- `action_conditioned` improves held-out `val_loss` substantially over `random_init` (`0.020151` vs `0.182539`) and outperforms `action_shuffled` slightly (`0.020151` vs `0.020209`) while retaining higher representation diversity (`effective_rank = 17.974` vs `14.030`, `latent_std_mean = 0.06086` vs `0.04054`) than `action_agnostic`.
- However, on 16 short random-policy `MiniGrid-DoorKey-5x5-v0` episodes at a 100-step CPU budget, `action_agnostic` achieves slightly lower raw Huber validation loss (`0.019811`) than `action_conditioned` (`0.020151`). Under uniform random exploration in `DoorKey-5x5`, many actions (`pickup`, `drop`, `toggle`, `done`, or `forward` into walls) leave pixels unchanged or produce small local changes, so an action-agnostic predictor has an optimization advantage over 100 steps by fitting the mode of stationary/average transitions before action-specific dynamics dominate.

---

## 11. Checkpoint Save/Load Evidence

- **Exact inference equivalence (`checkpoints/final_model.pt`):** `_verify_checkpoint_equivalence` reloads `final_model.pt` into a freshly instantiated `WorldModel` and compares `z_context`, `pred_latents`, and `target_latents` on a deterministic validation batch in `.eval()` mode; observed `max_abs_diff = 0.0` in both the CLI smoke run and the 100-step verification run (`#65`).
- **Exact resume training parity (`M2Trainer.train`):** `M2Trainer.train()` saves `train_rng.bit_generator.state` in checkpoint `extra` and restores it on `resume_from`. Independent verifier check (`#61`/`#65`) confirmed identical step 3 (`0.17043785750865936`) and step 4 (`0.15015153586864471`) losses and `torch.equal` weights between uninterrupted 4-step training and 2-step + resumed 2-step training (`tests/test_m2_training.py`).

---

## 12. Known Limitations

1. **Random-policy coverage in `MiniGrid-DoorKey-5x5-v0`:** Uniform random rollouts rarely pick up the key, unlock the door, or reach the goal, limiting coverage of action-critical state transitions until planner/RL data collection in M4+.
2. **Short CPU budget vs. action-agnostic loss:** At 16 episodes and 100 CPU steps, `action_conditioned` does not yet beat `action_agnostic` on raw held-out Huber loss (`0.020151` vs `0.019811`).
3. **Deferred M4–M8 subsystems:** Reward head (`R_omega`), termination head (`T_chi`), value head (`V_omega`), random-shooting / CEM planners, uncertainty ensembles, object slots, Crafter, and Atari/drone adapters are intentionally absent.
4. **CPU throughput:** Running two 1.12M-parameter models for 100 steps each on `160x160x3` frames took `426.65s` on CPU.

---

## 13. Unresolved / Provisional Design Decisions

- **Provisional defaults (`[PROPOSAL]`):** Numeric hyperparameters in `configs/m2_minigrid.yaml`, `src/acwl/config.py`, and `docs/04_MODEL_SELECTION.md` (`channels`, `latent_dim`, `context_length`, `prediction_horizon`, `horizon_weights`, `one_step_weight`, `lambda_var`, `lambda_cov`, `ema_decay`, `learning_rate`, `num_steps`, `preprocessing_version="rgb_float01_v1"`) remain `PROVISIONAL` until tuned on pilot validation runs and frozen prior to final evaluation (`docs/00_PROJECT_BRIEF.md` §6).
- **M2/M3 boundary note:** Per `docs/06_IMPLEMENTATION_PLAN.md`, `ActionEncoder` and the multi-step action-conditioned latent predictor (`F_theta` / `L_pred`) are formally listed under M3, and were implemented together with M2 in this vertical slice (`src/acwl/models/*`, `src/acwl/training/losses.py`). Satisfying the M3 acceptance gate where the action-conditioned predictor beats persistence and action-agnostic/shuffled baselines with larger margins on action-sensitive tasks (`DeterministicToyEnv` and longer/richer MiniGrid rollouts) remains the next empirical step.

---

## 14. Git Branch and Code Commit Hash

- **Git Branch:** `feat/m2-core-world-model`
- **Code Commit Hash:** `0f65094dd412a6cd37d7cde52177d8af81392a68`
