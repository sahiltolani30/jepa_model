# ACWL M2 Experimental Validation and Action-Conditioning Investigation

**Date:** 2026-12-11  
**Branch:** `feat/m2-core-world-model`  
**Code Commit:** `0f65094dd412a6cd37d7cde52177d8af81392a68`  
**Report Commit (`HEAD`):** `f0e3336ff905801672734a3625752b0cc0053e08`  
**Verdict:** **`partially demonstrated`**

---

## Executive Summary

An end-to-end investigation of the M2 world model on `MiniGrid-DoorKey-5x5-v0` across a shared `60`-episode dataset (`6,000` transitions; `48` train / `12` held-out validation episodes) and `3` random seeds (`42, 43, 44`) at `300` optimization steps reveals:

1. **No action-alignment, causality, leakage, or split bugs** exist in `src/acwl/models/` or `src/acwl/training/`. Every rollout step consumes its aligned future action token autoregressively with strict episode-key isolation.
2. **Action conditioning exerts a real, reproducible effect on held-out dynamics:** across all 3 seeds at step `300`, shuffling evaluation actions consistently increases validation loss (`+0.000145 +/- 0.000094`, positive on `3/3` seeds), and on **frame-changing 1-step transitions** (`obs_t != obs_{t+1}`, `36.1%` of validation steps), the action-conditioned model outperforms both `action_agnostic` (`0.024032 +/- 0.002004` vs. `0.025085 +/- 0.002471`) and `action_shuffled` (`0.024411 +/- 0.002280`) on **all 3/3 seeds**.
3. **Why the original `16`-episode / `100`-step test favored `action_agnostic` (and why pooled margins remain modest):** `65.7%` of all `RandomAgent` transitions (`63.9%` in validation) produce **zero pixel change** (`obs_frame_id == next_obs_frame_id` due to `done`, failed `pickup`/`drop`/`toggle`, and wall-blocked `forward`), where `action_agnostic` learns a lower-rank (`effective_rank = 11.453` vs. `18.965`) near-identity mapping (`static h1 = 0.003551` vs. `0.003996`). At `100` steps (`batch_size=16`, 3 seeds), `action_agnostic` still edges out `action_conditioned` overall (`0.023213` vs. `0.023499`); by `300` steps, `action_conditioned` reverses the 3-seed mean overall (`0.014576 +/- 0.001043` vs. `0.014979 +/- 0.001753`, `paired cond - agn = -0.000402 +/- 0.000729`), but the seed variance crosses zero (`Seed 42` still favors `action_agnostic` by `0.000288`), latent cosine perturbation across actions remains tiny (`>= 0.9987`), and controlled 3-way counterfactual matching (`0.467 +/- 0.168` vs. `0.333` chance) has a very small distance margin (`-0.000085 +/- 0.000056`).

Therefore, genuine action-conditioned prediction is **`partially demonstrated`** — statistically measurable on dynamic transitions and across seeds against shuffled controls, but weak in magnitude and not decisively separated from `action_agnostic` on pooled random-policy MiniGrid loss.

---

## Phase 1 — Code Inspection Findings

Inspected without modifying repository source code:
- `src/acwl/models/encoder.py`
- `src/acwl/models/action_encoder.py`
- `src/acwl/models/dynamics.py`
- `src/acwl/models/world_model.py`
- `src/acwl/training/losses.py`
- `src/acwl/training/dataset.py`
- `src/acwl/training/trainer.py`
- `src/acwl/training/experiment.py`
- `configs/m2_minigrid.yaml`

### Contract & Alignment Verification

| Check | Status | Code Evidence |
|---|---|---|
| Action-to-observation alignment | Verified | `ReplaySequenceSampler._build_batch` (`src/acwl/training/dataset.py:214-245`) places `obs_frame_id` `[t-K+1..t]` and `action_token` `[t-K+1..t-1]` in `context_obs`/`context_actions`, and `action_token` `[t..t+H-1]` paired with `next_obs_frame_id` (`o_{t+1..t+H}`) in `rollout_actions`/`target_obs`. |
| Step-`k` action consumption | Verified | `ActionConditionedPredictor.rollout` (`src/acwl/models/dynamics.py:155-161`) initializes `z_hat = z_start` and calls `z_hat = self.step(z_hat, action_embeds[:, k], grid_shape=validated_grid)` recursively for `k = 0..H-1`. |
| Action influence on predictor | Verified | `ActionEncoder` (`src/acwl/models/action_encoder.py:123-135`) embeds tokens into `out_dim=128`; `ActionConditionedPredictor.step` (`src/acwl/models/dynamics.py:111-114`) computes `gamma, beta = self.film(action_embed).chunk(2, dim=-1)` and modulates `h = h * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)`. `action_agnostic=True` ignores token IDs via learned constant `agnostic_embed`. |
| Comparable capacity | Verified | Identical module tree and `1,119,616` total parameters enforced in `run_m2_experiment` (`src/acwl/training/experiment.py:369-375`). |
| Zero future leakage | Verified | `TemporalContextModule` (`src/acwl/models/encoder.py:313-350`) zeroes left-padded invalid slots and attends only from query `K-1` over `0..K-1`. `WorldModel.encode_target` (`src/acwl/models/world_model.py:145-160`) runs under `torch.no_grad()` and `.detach()`. |
| Episode-disjoint train/val split | Verified | `run_m2_experiment` (`src/acwl/training/experiment.py:287-321`) splits via `store.train_val_episode_key_split` over `(env_id, run_id, episode_id)` and asserts empty intersection; `ReplaySequenceSampler` (`src/acwl/training/dataset.py:137-160`) iterates canonical sorted chains without crossing gaps or episode ends. |
| Equivalent evaluation conditions | Verified | Identical `val_sampler`, `.eval()`, `torch.no_grad()`, parameter/buffer/optimizer invariance assertions (`src/acwl/training/trainer.py:372-445`). |

### Implementation Notes vs. Experimental Limitations (Separated)

- **Implementation findings (non-corrupting, observed in existing code):**
  1. **Apple MPS `float64` incompatibility:** `check_finite_loss_and_grads` (`src/acwl/training/metrics.py:135`) and `WorldModel.ema_update` (`src/acwl/models/world_model.py:346`) cast tensors to `torch.float64`. Executing on `device="mps"` raises `TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64`. All evaluations in this report therefore ran on `cpu`.
  2. **Partial scope of `shuffle_actions` evaluation:** `M2Trainer._shuffle_valid_actions` (`src/acwl/training/trainer.py:320-334`) permutes `rollout_actions` across valid `[B, H]` entries while keeping `context_actions` (`[B, K-1]`) intact.
  3. **Spatially uniform action FiLM & parameter-activity asymmetry:** `ActionConditionedPredictor.step` broadcasts `(gamma, beta)` identically across all `N = 100` (`10x10`) spatial tokens even when an action affects only local agent cells, and `ActionEncoder` keeps `448` inactive `embedding` weights in `action_agnostic=True` vs. `64` inactive `agnostic_embed` weights in `action_agnostic=False` (<`0.04%` of `1.12M` parameters).
- **Experimental / data limitations:**
  1. **Original `16`-episode / `100`-step budget was small:** Under `configs/m2_minigrid.yaml`, `100` steps of `AdamW(lr=3e-4)` with `ema_decay=0.996` is early in optimization (`100` EMA steps leave `(1 - 0.996)^100` decay memory).
  2. **Heavy no-op dominance in `RandomAgent` `MiniGrid-DoorKey-5x5-v0`:** Most random discrete actions leave pixels completely unchanged (quantified below).

---

## Shared Dataset Details & Action Telemetry (Phase 3)

Collected once with `RandomAgent` (`MiniGrid-DoorKey-5x5-v0`, `max_steps=100`, `include_goal=False`) and shared identically across all seeds and model conditions via `ReplaySequenceSampler(context_length=4, horizon=4)`:

- **Episodes & Split:** `60` episodes total (`48` train / `12` held-out validation via `train_val_episode_key_split(val_fraction=0.2, seed=42)`), **`0` overlapping `EpisodeKey`s**.
- **Transitions & Windows:** `6,000` total transitions (`4,800` train windows, `1,200` validation windows); **`0` goal-reaching terminations** across all 60 random-policy episodes (`60/60` ended at 100-step truncation).
- **Zero-pixel-change (`obs_frame_id == next_obs_frame_id`) prevalence:**
  - Full dataset: **`3,944 / 6,000` (`65.7%` pixel-identical)** (`34.3%` dynamic).
  - Held-out validation set: **`767 / 1,200` (`63.9%` pixel-identical)** (`433 / 1,200` = `36.1%` dynamic).

| Action Token | Name | Count (`6000` total) | Frame Changed | Pixel Change Rate |
|---:|---|---:|---:|---:|
| `0` | `left` | `850` | `850` | `100.0%` |
| `1` | `right` | `870` | `870` | `100.0%` |
| `2` | `forward` | `857` | `157` | `18.3%` (`81.7%` blocked) |
| `3` | `pickup` | `903` | `89` | `9.9%` |
| `4` | `drop` | `785` | `65` | `8.3%` |
| `5` | `toggle` | `895` | `25` | `2.8%` |
| `6` | `done` | `840` | `0` | `0.0%` |

---

## Experimental Setup, Hardware, and Commands

- **Hardware & Runtime:** Apple M5 (`macOS-26.5.2-arm64`), 10 CPU cores (`torch==2.15.0`, `cpu_threads=4`, `device="cpu"`), 16 GiB RAM.
- **Model & Training Hyperparameters:** Identical to `configs/m2_minigrid.yaml` (`channels=[32,64,128,128]`, `latent_dim=128`, `predictor_hidden_dim=128`, `action_embed_dim=64`, `context_length=4`, `prediction_horizon=4`, `huber_delta=1.0`, `one_step_weight=0.5`, `lambda_var=0.05`, `lambda_cov=0.01`, `ema_decay=0.996`, `AdamW lr=3e-4`, `weight_decay=1e-4`, `grad_clip_norm=1.0`, `1,119,616` params), scaled to **`batch_size=16`**, **`num_steps=300`** (evaluated at steps `0`, `100`, `200`, `300`), across **`3` random seeds (`42, 43, 44`)**.
- **Measured Wall-Clock Runtimes (CPU):**
  - Seed 42 (300-step `action_conditioned` + 300-step `action_agnostic` + slice evals + Phase 2 probes): `1175.0s` (`19m 35s`)
  - Seed 43 (300-step both variants + slice evals): `1307.2s` (`21m 47s`)
  - Seed 44 (300-step both variants + slice evals): `1548.9s` (`25m 49s`)
- **Reproducible Commands (Evaluation Harness):**
  ```bash
  .venv/bin/python /Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_eval/run_investigation.py \
    --out-dir /Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_eval/run_data \
    --stage collect_and_seed42 --num-steps 300 --batch-size 16

  .venv/bin/python /Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_eval/run_investigation.py \
    --out-dir /Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_eval/run_data \
    --stage remaining_seeds --num-steps 300 --batch-size 16
  ```

---

## Phase 3 & 4 — Expanded Multi-Seed Results & Metrics

### 1. Learning Trajectory Across Checkpoints (Mean ± Std over Seeds `42, 43, 44`)

| Step | Condition | Held-Out `val_loss` | `h1` | `h2` | `h3` | `h4` | `eff_rank` | `latent_std_mean` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `0` | `random_init` | `0.166232 +/- 0.015213` | `0.106355` | `0.170868` | `0.238870` | `0.299613` | `32.172 +/- 1.603` | `0.04428 +/- 0.00213` |
| `100` | `action_conditioned` | `0.023499 +/- 0.002747` | `0.018171` | `0.024945` | `0.029702` | `0.033653` | `22.850 +/- 1.572` | `0.06564 +/- 0.00303` |
| `100` | `action_agnostic` | `0.023213 +/- 0.002566` | `0.017610` | `0.024508` | `0.029715` | `0.034366` | `18.960 +/- 0.799` | `0.05041 +/- 0.00495` |
| `100` | `action_shuffled` | `0.023601 +/- 0.002805` | `0.018270` | `0.025054` | `0.029801` | `0.033750` | `22.850 +/- 1.572` | `0.06564 +/- 0.00303` |
| `200` | `action_conditioned` | `0.017827 +/- 0.001416` | `0.013566` | `0.019070` | `0.022812` | `0.025741` | `20.913 +/- 1.043` | `0.07031 +/- 0.00373` |
| `200` | `action_agnostic` | `0.017383 +/- 0.001942` | `0.012986` | `0.018681` | `0.022526` | `0.025519` | `15.271 +/- 0.288` | `0.06283 +/- 0.01136` |
| `200` | `action_shuffled` | `0.017955 +/- 0.001486` | `0.013688` | `0.019208` | `0.022942` | `0.025870` | `20.913 +/- 1.043` | `0.07031 +/- 0.00373` |
| `300` | `action_conditioned` | **`0.014576 +/- 0.001043`** | `0.011226` | `0.015405` | `0.018482` | `0.021114` | **`18.965 +/- 1.002`** | `0.07926 +/- 0.00203` |
| `300` | `action_agnostic` | `0.014979 +/- 0.001753` | `0.011321` | `0.015895` | `0.019263` | `0.022063` | `11.453 +/- 3.056` | `0.10497 +/- 0.05867` |
| `300` | `action_shuffled` | `0.014722 +/- 0.001137` | `0.011367` | `0.015561` | `0.018627` | `0.021254` | `18.965 +/- 1.002` | `0.07926 +/- 0.00203` |

### 2. Paired Differences Across Matching Seeds & Splits

| Step | `cond - agnostic` (`mean +/- std`, `[min, max]`) | `shuffled - cond` (`mean +/- std`, `[min, max]`) |
|---:|---|---|
| `100` | `+0.000286 +/- 0.000461` (`[-0.000236, +0.000636]`) | `+0.000101 +/- 0.000059` (`[+0.000056, +0.000168]`) |
| `200` | `+0.000444 +/- 0.000550` (`[-0.000191, +0.000781]`) | `+0.000128 +/- 0.000078` (`[+0.000071, +0.000217]`) |
| `300` | `-0.000402 +/- 0.000729` (`[-0.001164, +0.000288]`) | **`+0.000145 +/- 0.000094`** (`[+0.000083, +0.000253]`) |

### 3. Per-Seed Final Results (`step = 300`) & Dynamic vs. Static Transition Decomposition

Every seed's `h1` (`val_1step_loss`) decomposed into `h1_dynamic` (`433` frame-changing steps where `obs_frame_id != next_obs_frame_id`) and `h1_static` (`767` pixel-identical steps):

| Seed | `val` Cond / Agn / Shuf | `h1_dynamic` Cond / Agn / Shuf (`n=433`) | `h1_static` Cond / Agn (`n=767`) |
|---:|---|---|---|
| `42` | `0.013830` / **`0.013542`** / `0.013914` | **`0.022896`** / `0.023393` / `0.023119` | `0.003742` / **`0.002724`** |
| `43` | **`0.014130`** / `0.014462` / `0.014230` | **`0.022855`** / `0.023942` / `0.023070` | `0.004321` / **`0.003839`** |
| `44` | **`0.015768`** / `0.016932` / `0.016021` | **`0.026346`** / `0.027921` / `0.027043` | **`0.003924`** / `0.004089` |
| **Mean ± Std** | **`0.014576 +/- 0.001043`** vs. `0.014979 +/- 0.001753` | **`0.024032 +/- 0.002004`** vs. `0.025085 +/- 0.002471` (`shuf: 0.024411 +/- 0.002280`) | `0.003996 +/- 0.000296` vs. **`0.003551 +/- 0.000727`** |

Seed 42 action-group `h1` breakdown (`step = 300`) confirms why overall pooling diluted the signal:
- `turn_0_1` (`n=356`): `cond = 0.023288` vs. `agn = 0.023928` (`-0.000640`)
- `forward_changed` (`n=29`, unblocked move): `cond = 0.023108` vs. `agn = 0.023704` (`-0.000596`)
- `forward_blocked` (`n=127`, wall no-op): `cond = 0.003732` vs. `agn = 0.002767` (`+0.000965`)
- `other_3_6` (`n=688`, mostly no-op `pickup`/`drop`/`toggle`/`done`): `cond = 0.004868` vs. `agn = 0.003868` (`+0.001000`)

### 4. Training Stability & Representation Variance (`step = 1..300`)

- **Loss convergence:** All 6 training runs converged monotonically with finite gradients and **`0.0` collapse warnings** (`collapse_warning_count = 0.0` everywhere):
  - Seed 42 `cond` train loss: `0.2783 -> 0.0620` (`max_grad_norm = 3.7301`, `end_ema_dist = 0.8840`)
  - Seed 43 `cond` train loss: `0.2865 -> 0.0616` (`max_grad_norm = 3.1608`, `end_ema_dist = 0.8965`)
  - Seed 44 `cond` train loss: `0.2451 -> 0.0697` (`max_grad_norm = 2.4272`, `end_ema_dist = 0.8821`)
- **Variance & effective rank:** At step `300`, `action_conditioned` consistently preserves higher effective rank across all 3 seeds (`18.965 +/- 1.002` vs. `11.453 +/- 3.056` for `action_agnostic`; `action_agnostic` variance also spiked unpredictably on Seed 44 to `var = 0.032257`, `rank = 7.93`, while `action_conditioned` stayed tightly clustered across seeds with `var = 0.0060..0.0068` and `cross_obs_var = 0.0586..0.0787`).

---

## Phase 2 — Action Sensitivity & Controlled Counterfactual Results (`Seed 42`, `step = 300` Checkpoint)

Evaluated on `256` held-out validation windows (all `4` horizon steps valid):

### 1. Action Encoder Embedding Geometry (`u_0 .. u_6`)
- Off-diagonal pairwise cosine similarities across the `7` action embeddings: `min = 0.568`, `mean = 0.727`, `max = 0.852`.
- Off-diagonal pairwise L2 distances: `min = 3.442`, `mean = 5.597`, `max = 7.652`.
- `ActionEncoder` learns distinct, non-collapsed embeddings, though embeddings remain positively correlated (`cos ~ 0.73`).

### 2. Horizon-Wise Prediction Sensitivity (`pred_latents` Difference Relative to Correct Actions)

- Across-action prediction standard deviation (`[7, B, H, N, D].std(dim=0).mean`) increases smoothly across rollout horizons:
  - `h1 = 0.01047`, `h2 = 0.02093`, `h3 = 0.03139`, `h4 = 0.04186` (proving recursive action accumulation across `k = 1..4`).

| Sequence Variant | `val_pred_loss` (`n=256`) | L2 Diff (`h1, h2, h3, h4`) | Cosine Sim to Correct (`h1 .. h4`) |
|---|---:|---|---|
| **Correct actions** | **`0.014447`** | `0.000, 0.000, 0.000, 0.000` | `1.00000 .. 1.00000` |
| **Shuffled actions** | `0.014540` | `0.153, 0.223, 0.296, 0.327` | `0.99992 .. 0.99974` |
| Repeated `0_left` | `0.014796` | `0.222, 0.439, 0.657, 0.875` | `0.99987 .. 0.99870` |
| Repeated `1_right` | `0.014709` | `0.200, 0.383, 0.568, 0.756` | `0.99989 .. 0.99899` |
| Repeated `2_forward` | `0.014529` | `0.114, 0.195, 0.267, 0.331` | `0.99995 .. 0.99972` |
| Repeated `3_pickup` | `0.014557` | `0.108, 0.192, 0.268, 0.338` | `0.99995 .. 0.99972` |
| Repeated `4_drop` | `0.014532` | `0.117, 0.212, 0.299, 0.380` | `0.99995 .. 0.99965` |
| Repeated `5_toggle` | `0.014582` | `0.117, 0.216, 0.309, 0.400` | `0.99994 .. 0.99961` |
| Repeated `6_done` | `0.014621` | `0.125, 0.238, 0.349, 0.458` | `0.99994 .. 0.99950` |

*Key observation:* Replacing sequences with `left` or `right` shifts predicted latents ~`2x` farther than no-op-dominated actions (`forward`, `pickup`, `done`), matching actual environment dynamics (`100%` frame change vs. `0–18%`), yet cosine similarity to correct predictions never drops below `0.9987`.

### 3. Controlled MiniGrid Counterfactual Comparison vs. Ground-Truth Next Observations

Probed `20` distinct states in `MiniGrid-DoorKey-5x5-v0` where `left (0)`, `right (1)`, and `forward (2)` produce three distinct ground-truth RGB outcomes, comparing predicted `F_theta(z_t, A_eta(a))` against target encodings `E_xi(o_{t+1}^(b))`:

- **3-way movement counterfactual accuracy (`left / right / forward`, chance = `0.333`):** **`0.467 +/- 0.168`**
- **3-way diagonal minus off-diagonal Huber loss:** **`-0.000085 +/- 0.000056`**
- **7-way counterfactual accuracy (chance = `0.143`):** **`0.200 +/- 0.072`**

Mean 3x3 distance matrix across the `20` counterfactual states (`rows = predicted action`, `cols = true outcome`):

| Predicted Action \ True Outcome | `left` | `right` | `forward` |
|---|---:|---:|---:|
| **`pred left`** | `0.022530` | `0.021184` | `0.023308` |
| **`pred right`** | `0.022465` | `0.021119` | `0.023196` |
| **`pred forward`** | `0.022640` | `0.021250` | **`0.023116`** |

Cross-outcome target separation (~`0.001–0.002`) is an order of magnitude larger than the action-conditioning delta (`~0.0001`), confirming why counterfactual matching is only modestly above chance.

---

## Phase 5 — Research Interpretation

1. **Does the current predictor use action information?**  
   **Yes, weakly.** `shuffled - cond` validation loss is strictly positive (`+0.000145 +/- 0.000094`) across all 3 seeds at step `300`, `across_action_pred_std` grows monotonically across horizons (`0.0105 -> 0.0419`), and turning actions (`left`/`right`) shift predicted latents roughly twice as much as rare/static actions (`forward`/`pickup`/`done`).

2. **Does action conditioning improve prediction accuracy?**  
   **On frame-changing transitions, yes (`3/3` seeds); on pooled random-policy data, only marginally and not consistently across all seeds.** Mean 3-seed step-300 `val_loss` favors `action_conditioned` (`0.014576` vs. `0.014979`), with `cond - agnostic = -0.000402 +/- 0.000729`, but Seed 42 (`+0.000288`) still favors `action_agnostic`. On the `433` dynamic `h1` validation transitions, `action_conditioned` beats `action_agnostic` on every seed (`0.024032` vs. `0.025085`).

3. **Does it improve only certain horizons?**  
   At step `300`, `action_conditioned` has a larger mean gap over `action_agnostic` at longer horizons (`h1: -0.000095`, `h2: -0.000490`, `h3: -0.000781`, `h4: -0.000949`), though per-seed variance remains comparable to those means (`~0.001`). Against `action_shuffled`, degradation is consistent across all 4 horizons (`h1: +0.000141`, `h2: +0.000156`, `h3: +0.000145`, `h4: +0.000140`).

4. **Is the action encoder learning distinguishable representations?**  
   **Yes**, off-diagonal cosine similarities (`0.568..0.852`) and L2 distances (`3.44..7.65`) confirm the `7` action embeddings do not collapse to a single vector.

5. **Is the predictor ignoring actions because visual information is sufficient?**  
   **Largely yes under the current dataset and joint EMA objective.** Because `63.9%–65.7%` of transitions are pixel-identical and `E_phi`/`E_xi` co-adapt on stationary tiles across `100x10` tokens (where ~80–90% of tiles never move), predicting `z_{t+1} ≈ z_t` already explains most normalized Huber loss (`static h1 ≈ 0.003–0.004`), leaving weak optimization pressure on spatially global FiLM action modulation (`cos_sim >= 0.9987`).

6. **Is the dataset sufficiently diverse in actions and transitions?**  
   **No.** Uniform random exploration in `MiniGrid-DoorKey-5x5-v0` gives balanced *action token counts* (~850 each), but severely imbalanced *dynamic transitions*: `0/60` episodes solved the task, `0%` of `done` and `18.3%` of `forward` actions changed frames, leaving key/door/goal state changes rare.

7. **Are there implementation or experimental design defects?**  
   No alignment, leakage, or split bugs in the M2 training pipeline. Experimentally, `configs/m2_minigrid.yaml`'s `16`-episode / `100`-step budget was too short (`action_agnostic` won at step 100 in 2/3 seeds due to faster optimization of a single constant bias), and pooled `val_loss` without dynamic-vs-static breakdown masked genuine gains on frame-changing steps. Technically, `torch.float64` casts in `metrics.py:135` and `world_model.py:346` block MPS GPU acceleration.

8. **What is the smallest justified improvement?**  
   Without rewriting the architecture or objective:
   - Track and report **dynamic (`obs_t != obs_{t+1}`) vs. static transition loss** alongside pooled `val_loss`, and evaluate on an action-sensitive benchmark (`DeterministicToyEnv` or reduced-no-op exploration / higher step budget once MPS `float64` casts are replaced with `float32` accumulation).
   - Once hardware budget permits longer training, test whether weighting or focusing training/evaluation on spatially localized transitions strengthens `F_theta`'s counterfactual separation above `-0.000085`.

---

## Limitations & Final Verdict

- **Limitations:** Evaluation ran for `300` CPU steps across `3` seeds (`batch_size=16`) rather than `2,000+` steps due to CPU throughput (`~0.68s/step`, `~67 min` total across 3 seeds); random rollouts had `0` goal completions; evaluation used `MiniGrid-DoorKey-5x5-v0` only (no environment transfer claimed).
- **Final Verdict:** **`partially demonstrated`** — action alignment and causality are sound and `action_conditioned` consistently beats `action_shuffled` across all seeds (`3/3`) and beats `action_agnostic` on all seeds (`3/3`) on dynamic frame-changing transitions, but overall pooled margins (`-0.000402 +/- 0.000729`) and counterfactual selectivity (`0.467` 3-way vs. `0.333` chance) are not yet strong enough to claim decisive action-conditioned advantage on MiniGrid `DoorKey-5x5`.
