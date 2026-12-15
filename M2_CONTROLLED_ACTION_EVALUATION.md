# ACWL M2 Controlled Counterfactual & Action-Conditioned Evaluation

**Date:** 2026-12-11  
**Branch:** `feat/m2-core-world-model`  
**Code Commits:** `0f65094dd412a6cd37d7cde52177d8af81392a68` (M2 implementation), `f0e3336ff905801672734a3625752b0cc0053e08` (`HEAD`, prior evaluation report)  
**Uncommitted Working-Tree Additions (verified by tests, preserved untouched during Phase 4):**
- MPS `float64` compatibility (`_accum_dtype`): [world_model.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/world_model.py), [ema.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/ema.py), [metrics.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/metrics.py), [test_m2_mps_compat.py](file:///Users/harshitatolani/Sahil/ml/jepa/tests/test_m2_mps_compat.py) (`25 passed in 5.30s` across MPS + M2 unit/integration suites)
- Counterfactual dataset & sampling utilities: [counterfactual.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/data/counterfactual.py), [test_m2_counterfactual.py](file:///Users/harshitatolani/Sahil/ml/jepa/tests/test_m2_counterfactual.py) (`6 passed in 11.46s`)

**Final Verdict:** **`partially demonstrated`** — On matched balanced-dataset training (`600` steps, `3` seeds), `action_conditioned` decisively outperforms both `action_agnostic` (`-46.4%` on `val_sampler`, `3/3` seeds; `-46.6%` on counterfactual `h1_dynamic`, `3/3` seeds) and `action_shuffled` (`+32.7%` error on shuffle, `3/3` seeds), and raises dynamic-vs-dynamic counterfactual pairwise accuracy to `0.7077 +/- 0.0221` (`0.500` chance) with `5.6x` larger latent action separation. However, general state-conditional counterfactual accuracy remains incomplete due to an unconditional `toggle` shift bias on static non-door states (`static toggle h1 = 0.0077–0.0265` vs `action_agnostic` `0.0024`), moderate overall counterfactual ranking (`distinct top-1 = 0.4069 +/- 0.0667` vs `0.250` chance; `pairwise = 0.6150 +/- 0.0296`), and latent rank compression (`effective_rank = 4.332` on `val_sampler`, `2.678` on unique `s_0`).

---

## 1. Phase 1 — Random-Policy Dataset Audit (`shared_replay`)

Audited via [audit_and_collect.py](file:///Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_controlled/audit_and_collect.py) and persisted in [phase1_audit.json](file:///Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_controlled/data/phase1_audit.json) over all `60` episodes (`6,000` transitions) of `MiniGrid-DoorKey-5x5-v0` collected with `RandomAgent` (`max_steps=100`, `include_goal=False`, **`0` replay verification mismatches**):

1. **Severe state-bucket skew:**
   - `facing_wall_or_closed_door`: `4,131 / 6,000` (`68.85%`)
   - `facing_key`: `627` (`10.45%`)
   - `facing_empty`: `558` (`9.30%`)
   - `carrying_key_facing_empty`: `436` (`7.27%`)
   - `open_door_goal_room`: `128` (`2.13%`)
   - `carrying_key_facing_door`: `120` (`2.00%`)
   - `facing_goal`: `0` (`0.00%`)
2. **Uniform action tokens vs. sparse dynamic outcomes:**
   - Action frequencies are uniform (`left=850`, `right=870`, `forward=857`, `pickup=903`, `drop=785`, `toggle=895`, `done=840`, each `13.08%–15.05%`), yet **`3,944 / 6,000` (`65.73%`) of transitions are pixel-identical** (`obs_frame_id == next_obs_frame_id`).
   - `forward` is blocked by walls/closed doors **`700 / 857` (`81.68%`)** of the time (`18.32%` frame-changing).
   - Non-rotational interaction actions rarely alter pixels: `pickup` `9.86%` (`89/903`), `drop` `8.28%` (`65/785`), `toggle` `2.79%` (`25/895`), `done` `0.00%` (`0/840`), whereas `left` and `right` are `100.0%` frame-changing.
3. **Visual change & outcome diversity:**
   - Semantic change counts: `no_change=3,944 (65.73%)`, `agent_rotated=1,720 (28.67%)`, `agent_moved=157 (2.62%)`, `key_picked_up=89 (1.48%)`, `key_dropped=65 (1.08%)`, `door_toggled=25 (0.42%)`, `goal_reached=0 (0.00%)`.
   - Pixel MSE: mean `290.90` (`std=447.95`, `p50=0.0`, `p90=1031.92`, `nonzero_mean=848.94`); changed-pixel fraction mean `0.0954` (`nonzero_mean=0.2785`).
   - Outcome diversity: `180` distinct `obs_frame_id`s, `182` distinct `next_obs_frame_id`s, weighted conditional entropy `H(O' | S_bucket, A) = 4.8456` bits.
4. **Zero task completions:** **`0 / 60` (`0.0%`) terminated** (`goal_reached=0`); **`60 / 60` (`100.0%`) truncated** at `100` steps.

---

## 2. Phase 2 & 3 — Controlled Counterfactual Collection & Balanced Dataset

Implemented in [counterfactual.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/data/counterfactual.py) and generated into `/Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_controlled/data/`:
- [counterfactual_index.json](file:///Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_controlled/data/counterfactual_index.json)
- [phase3_dataset_stats.json](file:///Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_controlled/data/phase3_dataset_stats.json)

### Methodology & Guarantees
- **Independent Prefix Replay & Equivalence:** Seeded BFS (`discover_minigrid_starting_states`, `base_seed=1000..`, `context_length=4`, `horizon=4`) discovers `100` distinct starting states `s_0` across `7` balanced diagnostic buckets. For every starting state `s_0` and each of the `7` discrete actions `a in {0..6}`, the simulator resets independently from `spec.seed`, replays `prefix_actions`, verifies byte-identical RGB (`s0_obs_frame_id`) and diagnostic hash (`s0_diag_hash`) equivalence (`verify_starting_state_equivalence`), executes counterfactual action `a` at `s_0`, and continues with fixed `continuation_actions = [2, 0, 2]` (`forward, left, forward`).
- **Strictly Disjoint Train/Val Split:** Stratified split (`val_fraction=0.2`, `seed=42`) assigns **`80` train starting states (`560` branch episodes, `4,828` `ReplaySequenceSampler` train anchors)** and **`20` held-out validation starting states (`140` branch episodes, `1,178` `ReplaySequenceSampler` validation windows, `140` counterfactual `s_0` anchor probes)** with `starting_state_split_disjoint = true` and `seed_split_disjoint = true`.

### Balanced Dataset Statistics (`700` Branches Across `100` States)

| State Bucket | Total States (`100`) | Train (`80`) | Val (`20`) |
|---|---:|---:|---:|
| `facing_empty` | `15` | `12` | `3` |
| `facing_wall_or_closed_door` | `15` | `12` | `3` |
| `facing_key` | `14` | `11` | `3` |
| `carrying_key_facing_empty` | `14` | `11` | `3` |
| `carrying_key_facing_door` | `14` | `11` | `3` |
| `open_door_goal_room` | `14` | `12` | `2` |
| `facing_goal` | `14` | `11` | `3` |

- **Counterfactual `s_0` branch outcomes (`700` branches; `140` val probes):**
  - Overall `frame_changed`: `313 / 700` (`44.71%` vs. `34.27%` in `shared_replay`); in `20` val states: `62 / 140` (`44.29%`) dynamic, `78 / 140` (`55.71%`) static.
  - Per-action `frame_changed` across `100` states (val `20` states): `left = 100%` (`20/20`), `right = 100%` (`20/20`), `forward = 57%` (`11/20`), `drop = 28%` (`5/20`), `pickup = 14%` (`3/20`), `toggle = 14%` (`3/20`), `done = 0%` (`0/20`).
  - Distinct outcomes per state: mean `4.13` (min `3`, max `5`; val mean `4.10`); `700 / 700` (`100%`) `distinguishable_from_other_actions = true`; `14` positive-reward `terminated` transitions (`facing_goal + forward`, `3` in val).
- **Important property of `ReplaySequenceSampler` sliding windows (`train_sampler=4,828`, `val_sampler=1,178`):**
  - Because `ReplaySequenceSampler` creates anchor windows across every transition of each `560` train / `140` val branch episode (including `7x` shared BFS prefixes and `[2, 0, 2]` continuations), **`train_sampler` `h1` is `77.28%` dynamic (`3,731 / 4,828`)** and **`val_sampler` `h1` is `76.32%` dynamic (`899 / 1,178`)**, with higher dynamic rates for `pickup` (`84.70%` train / `79.66%` val) and `toggle` (`71.37%` train / `69.09%` val) than at the `s_0` counterfactual probes (`15%` dynamic for both `pickup` and `toggle`).

---

## 3. Phase 6 — MPS Acceleration & `action_shuffled` Audit Summary

Before Phase 4 evaluation, two prerequisite engineering checks were completed:
1. **MPS `float64` Compatibility & Speedup:**
   - Replaced unconditional `torch.float64` casts with `_accum_dtype(device)` (`torch.float32` on MPS, `torch.float64` elsewhere) in [metrics.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/metrics.py), [ema.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/ema.py), and [world_model.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/world_model.py), verified by [test_m2_mps_compat.py](file:///Users/harshitatolani/Sahil/ml/jepa/tests/test_m2_mps_compat.py) (`25 passed in 5.30s` across MPS + M2 unit/integration suites; `10`-step `batch_size=16` benchmark achieved **`5.78x` train-step speedup**, `0.122s/step` on MPS vs `0.708s/step` on CPU).
   - **1-batch CPU vs. MPS parity check in [run_phase4_eval.py](file:///Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_controlled/run_phase4_eval.py) (`batch_size=32`, `Seed 42`):**
     - `forward` max abs diff: `z_context = 8.49e-6`, `pred_latents = 1.31e-5`, `target_latents = 8.11e-6`.
     - `train_step` loss abs diff: `2.98e-8` (`pred_loss` diff `0.0`, `grad_norm` diff `2.61e-7`).
2. **Read-Only Audit of `_shuffle_valid_actions` ([trainer.py:320-334](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/trainer.py#L320-L334)):**
   - `_shuffle_valid_actions` permutes `rollout_actions[valid_mask]` across all valid `(B, H)` positions in the batch while keeping `context_actions` (`[B, K-1]`), `context_obs`, `context_mask`, and `target_obs` fixed.
   - Keeping `context_actions` fixed ensures `z_context` (`z_t`) is identical between normal and shuffled evaluations, cleanly isolating `F_theta`'s sensitivity to future actions. No modification to `trainer.py` was needed.

---

## 4. Phase 4 — Experimental Setup, Hardware, and Commands

- **Hardware & Runtime:** Apple M5 (`macOS-26.5.2-arm64`), `python 3.11.16`, `torch 2.15.0`, **`device="mps"`** (`mps_available=True`, `cpu_threads=4`).
- **Model & Training Hyperparameters (Unchanged M2 Defaults from [m2_minigrid.yaml](file:///Users/harshitatolani/Sahil/ml/jepa/configs/m2_minigrid.yaml)):**
  - `WorldModel` (`1,119,616` params; identical parameter count for `action_conditioned` and `action_agnostic`), `channels=(32, 64, 128, 128)`, `latent_dim=128`, `predictor_hidden_dim=128`, `action_embed_dim=64`, `context_length=4`, `horizon=4`, `normalize_features=True`, `huber_delta=1.0`, `one_step_weight=0.5`, `horizon_weights=None` (`1/k` normalized), `lambda_var=0.05`, `lambda_cov=0.01`, `variance_gamma=1.0`, `ema_decay=0.996`, `AdamW(lr=3e-4, weight_decay=1e-4)`, `grad_clip_norm=1.0`, `batch_size=32`, **`num_steps=600`** across **`3` seeds (`42, 43, 44`)**.
- **Command Run & Output Paths:**
  ```bash
  .venv/bin/python /Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_controlled/run_phase4_eval.py \
    --device mps --num-steps 600 --batch-size 32 --seeds 42 43 44
  ```
  - Summary JSON: [summary.json](file:///Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_controlled/eval_results/summary.json)
  - Protocol A JSON: [protocol_a_results.json](file:///Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_controlled/eval_results/protocol_a_results.json)
  - Per-seed JSONs & checkpoints: [eval_results/](file:///Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_controlled/eval_results)
- **Measured MPS Wall-Clock Runtimes & Training Stability (`0` collapse warnings, `100%` finite losses/grads):**
  - Total Protocol B runtime (`3` seeds × `2` variants × `600` steps + multi-checkpoint evals): **`1,249.85s` (`20m 50s`)** (Protocol A: `22.46s`).
  - Seed 42: `cond = 197.22s` (`0.2495s/step`, `max_grad=6.559`), `agn = 184.60s` (`0.2589s/step`, `max_grad=6.503`), `0` collapse warnings.
  - Seed 43: `cond = 236.14s` (`0.2950s/step`, `max_grad=6.805`), `agn = 193.30s` (`0.2726s/step`, `max_grad=6.927`), `0` collapse warnings.
  - Seed 44: `cond = 225.23s` (`0.2807s/step`, `max_grad=4.175`), `agn = 185.82s` (`0.2632s/step`, `max_grad=4.156`), `0` collapse warnings.

---

## 5. Protocol A — Zero-Shot Transfer (`Seed 42` 60-Ep Random Policy -> Balanced Counterfactual Val)

Evaluated [action_conditioned_final.pt](file:///Users/harshitatolani/.gemini/antigravity/brain/2465f69a-ca93-47cf-86c8-e44a297e0d34/scratch/m2_eval/run_data/seed_42/action_conditioned_final.pt) (`step=300`) alongside `random_init` (`Seed 42`) on the `20` held-out validation starting states (`1,178` `val_sampler` windows and `140` counterfactual `s_0` anchor probes):

### A.1 Overall, Horizon, Dynamic-vs-Static, and Shuffled Control

| Condition | Dataset | `val_loss` | `h1` | `h2` | `h3` | `h4` | `h1_dynamic` | `h1_static` | `eff_rank` | `cross_obs_var` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_init` | `val_sampler` (`1178`) | `0.207173` | `0.134985` | `0.218366` | `0.293748` | `0.358100` | `0.147506` | `0.094639` | `28.294` | `0.116684` |
| `zero_shot_seed42` | `val_sampler` (`1178`) | **`0.030053`** | **`0.022236`** | **`0.032888`** | **`0.038743`** | **`0.044061`** | **`0.027783`** | **`0.004364`** | `16.787` | `0.071858` |
| `zero_shot_shuffled` | `val_sampler` (`1178`) | `0.030125` | `0.022337` | `0.032970` | `0.038756` | `0.044078` | `0.027898` | `0.004420` | `16.787` | `0.071858` |
| `random_init` | `cf_anchor` (`140`) | `0.191680` | `0.119131` | `0.195892` | `0.285252` | `0.348688` | `0.150114` | `0.094504` | `10.492`* | `0.119598`* |
| `zero_shot_seed42` | `cf_anchor` (`140`) | **`0.020426`** | **`0.014919`** | **`0.021525`** | **`0.026908`** | **`0.031612`** | **`0.027318`** | `0.005064` | `7.563`* | `0.073307`* |
| `zero_shot_shuffled` | `cf_anchor` (`140`) | `0.020494` | `0.014975` | `0.021661` | `0.026927` | `0.031654` | `0.027447` | **`0.005063`** | `7.563`* | `0.073307`* |

*\*`cf_anchor` `eff_rank` and `cross_obs_var` are computed over the `20` unique `s_0` starting states.*
- Shuffling actions increases `zero_shot_seed42` loss by `+0.000073` on `val_sampler` (`h1_dynamic: +0.000116`) and `+0.000068` on `cf_anchor` (`h1_dynamic: +0.000129`).

### A.2 Protocol A Per-Action Losses (`zero_shot_seed42`)

| Action | `val_sampler` `h1` (`n`) | `val_sampler` Rollout | `cf_anchor` `h1` (`n=20`) | `cf_anchor` Rollout (`n=20`) |
|---|---:|---:|---:|---:|
| `left` | `0.025701` (`341`) | `0.029045` | `0.027297` | `0.031984` |
| `right` | `0.028377` (`125`) | `0.034058` | `0.026984` | `0.023194` |
| `forward` | `0.019042` (`485`) | `0.023999` | `0.015781` | `0.019429` |
| `pickup` | `0.014463` (`118`) | `0.023909` | `0.007181` | `0.015782` |
| `drop` | `0.011645` (`34`) | `0.021168` | `0.008241` | `0.015120` |
| `toggle` | `0.044438` (`55`) | `0.058663` | `0.013893` | `0.022711` |
| `done` | `0.005060` (`20`) | `0.013364` | `0.005060` | `0.013364` |

### A.3 Protocol A Counterfactual Ranking & Separation (`20` Held-Out States)

- **Pairwise discrimination (`o'^(a) != o'^(b)`, `606` pairs, chance `0.500`):**
  - `random_init`: `0.4967` (`dyn_dyn=0.5000`, `dyn_stat=0.4957`, margin `-0.000002`).
  - `zero_shot_seed42`: **`0.7541`** (`dyn_dyn=0.6159` over `138` pairs; `dyn_stat=0.7949` over `468` pairs; margin `+0.000148`).
- **Distinct-outcome ranking (`M in 3..5`, chance `0.2500`):**
  - `random_init`: `top-1 = 0.2500`, `MRR = 0.5167`, `dyn-only top-1 = 0.3042` (chance `0.3375`), `7-way top-1 = 0.1429`.
  - `zero_shot_seed42`: **`top-1 = 0.4008`**, **`MRR = 0.6515`**, `dyn-only top-1 = 0.3917` (`MRR = 0.6618`), `7-way top-1 = 0.2571` (`outcome-equiv top-1 = 0.5500`, `MRR = 0.5026`).
- **Prediction separation from identical `s_0`:**
  - `zero_shot_seed42` counterfactual `[a, 2, 0, 2]` (`h1..h4`): `L2 = [0.16328, 0.16665, 0.16673, 0.15991]`, `cos_dist = [0.000079, 0.000077, 0.000069, 0.000061]`, `std = [0.00945, 0.00961, 0.00962, 0.00935]`.
  - Repeated `[a, a, a, a]` (`h1..h4`): `L2 = [0.16328, 0.32648, 0.48977, 0.65327]`, `cos_dist = [0.000079, 0.000290, 0.000601, 0.000989]`, `std = [0.00945, 0.01891, 0.02838, 0.03787]`.

---

## 6. Protocol B — Matched `600`-Step Multi-Seed Results (`Seeds 42, 43, 44`)

Trained from scratch on the `80` train starting states (`560` episodes, `4,828` anchors) with identical seeds, batch order, and `1,119,616` parameter budget. All metrics below are **mean ± std across seeds `[42, 43, 44]`** (with per-seed breakdowns at step `600`).

### B.1 Training Curves (`step 1, 100, 300, 600`)

| Seed | Variant | `step 1` `loss` (`pred`) | `step 100` `loss` (`pred`) | `step 300` `loss` (`pred`) | `step 600` `loss` (`pred`) | `step 600` `rank` / `var` |
|---:|---|---:|---:|---:|---:|---:|
| `42` | `action_conditioned` | `0.3192` (`0.2077`) | `0.0863` (`0.0325`) | `0.0538` (`0.0147`) | **`0.0436` (`0.0079`)** | `3.69` / `0.05474` |
| `42` | `action_agnostic` | `0.3207` (`0.2087`) | `0.0875` (`0.0331`) | `0.0570` (`0.0167`) | `0.0534` (`0.0157`) | `3.24` / `0.05532` |
| `43` | `action_conditioned` | `0.2853` (`0.1780`) | `0.0893` (`0.0337`) | `0.0515` (`0.0132`) | **`0.0439` (`0.0079`)** | `2.87` / `0.05416` |
| `43` | `action_agnostic` | `0.2851` (`0.1778`) | `0.0926` (`0.0349`) | `0.0553` (`0.0158`) | `0.0568` (`0.0169`) | `2.74` / `0.07053` |
| `44` | `action_conditioned` | `0.3021` (`0.1918`) | `0.0905` (`0.0359`) | `0.0545` (`0.0158`) | **`0.0420` (`0.0068`)** | `3.37` / `0.06359` |
| `44` | `action_agnostic` | `0.3021` (`0.1916`) | `0.0915` (`0.0363`) | `0.0585` (`0.0187`) | `0.0467` (`0.0098`) | `2.94` / `0.07178` |

### B.2 Validation Learning Trajectory (`val_sampler`, `1,178` Windows, Mean ± Std)

| Step | Condition | `val_loss` | `h1` | `h2` | `h3` | `h4` | `h1_dynamic` (`899`) | `h1_static` (`279`) | `eff_rank` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `random_init` | `0.191522 ± 0.014221` | `0.127951` | `0.201195` | `0.267177` | `0.325588` | `0.141242` | `0.085125` | `29.038 ± 0.649` |
| `100` | `action_conditioned` | `0.031867 ± 0.003235` | `0.024812` | `0.033650` | `0.039949` | `0.045745` | `0.028618` | `0.012549` | `15.553 ± 1.039` |
| `100` | `action_agnostic` | `0.032305 ± 0.003848` | `0.024900` | `0.034028` | `0.040758` | `0.047209` | `0.028900` | `0.012009` | `11.913 ± 1.016` |
| `100` | `action_shuffled` | `0.032377 ± 0.003480` | `0.025161` | `0.034233` | `0.040627` | `0.046530` | `0.029104` | `0.012475` | `15.553 ± 1.039` |
| `300` | `action_conditioned` | `0.014167 ± 0.001664` | `0.009880` | `0.014795` | `0.019143` | `0.023425` | `0.011325` | `0.005224` | `5.567 ± 0.540` |
| `300` | `action_agnostic` | `0.016601 ± 0.002289` | `0.011224` | `0.017489` | `0.022775` | `0.028101` | `0.013255` | `0.004678` | `4.221 ± 0.311` |
| `300` | `action_shuffled` | `0.015813 ± 0.002470` | `0.010978` | `0.016529` | `0.021410` | `0.026261` | `0.012847` | `0.004954` | `5.567 ± 0.540` |
| `600` | `action_conditioned` | **`0.007145 ± 0.001204`** | **`0.004559`** | **`0.007407`** | **`0.010080`** | **`0.013053`** | **`0.005094`** | `0.002836` | **`4.332 ± 0.366`** |
| `600` | `action_agnostic` | `0.013325 ± 0.001368` | `0.008497` | `0.013712` | `0.018612` | `0.024811` | `0.010102` | `0.003327` | `3.998 ± 0.194` |
| `600` | `action_shuffled` | `0.009485 ± 0.002440` | `0.006016` | `0.009928` | `0.013450` | `0.017194` | `0.007153` | **`0.002351`** | `4.332 ± 0.366` |

### B.3 Counterfactual Anchor Batch Trajectory (`cf_anchor`, `140` Probes = `20` States × `7` Actions)

| Step | Condition | `val_loss` | `h1` | `h2` | `h3` | `h4` | `h1_dynamic` (`62`) | `h1_static` (`78`) | `unique20 rank` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `random_init` | `0.174183 ± 0.015270` | `0.110449` | `0.176394` | `0.256581` | `0.314836` | `0.142906` | `0.084649` | `10.875 ± 0.332` |
| `100` | `action_conditioned` | `0.026362 ± 0.002242` | `0.021722` | `0.026619` | `0.032217` | `0.036596` | `0.031592` | `0.013878` | `6.435 ± 0.389` |
| `100` | `action_agnostic` | `0.026126 ± 0.002730` | `0.021118` | `0.026229` | `0.032319` | `0.037696` | `0.031752` | `0.012665` | `5.238 ± 0.532` |
| `100` | `action_shuffled` | `0.026446 ± 0.002315` | `0.021728` | `0.026758` | `0.032265` | `0.036674` | `0.032061` | `0.013514` | `6.435 ± 0.389` |
| `300` | `action_conditioned` | `0.012061 ± 0.001691` | `0.009910` | `0.012272` | `0.014480` | `0.017022` | `0.013359` | `0.007168` | `3.051 ± 0.268` |
| `300` | `action_agnostic` | `0.012636 ± 0.001506` | `0.009517` | `0.013443` | `0.015682` | `0.019432` | `0.015298` | `0.004922` | `2.390 ± 0.144` |
| `300` | `action_shuffled` | `0.011955 ± 0.001480` | `0.009360` | `0.012474` | `0.014518` | `0.017149` | `0.014727` | `0.005094` | `3.051 ± 0.268` |
| `600` | `action_conditioned` | **`0.006951 ± 0.001798`** | **`0.005911`** | **`0.007240`** | **`0.007941`** | **`0.009218`** | **`0.006344`** | `0.005566` | `2.678 ± 0.264` |
| `600` | `action_agnostic` | `0.009453 ± 0.000674` | `0.007194` | `0.010596` | `0.010827` | `0.014371` | `0.011876` | `0.003472` | `2.358 ± 0.109` |
| `600` | `action_shuffled` | `0.006664 ± 0.001505` | `0.004863` | `0.007224` | `0.008565` | `0.010210` | `0.008120` | **`0.002274`** | `2.678 ± 0.264` |

### B.4 Paired Differences & Per-Seed Final Results (`step = 600`)

| Paired Comparison | `val_sampler` (`1,178`) Mean ± Std (Seeds `42, 43, 44`) | `cf_anchor` (`140`) Mean ± Std (Seeds `42, 43, 44`) |
|---|---|---|
| `cond - agnostic` (`val_loss`) | **`-0.006180 ± 0.000743`** (`[-0.005345, -0.006423, -0.006771]`) | **`-0.002501 ± 0.002186`** (`[-0.001094, -0.005020, -0.001390]`) |
| `cond - agnostic` (`h1_dynamic`) | **`-0.005008 ± 0.000767`** (`[-0.004171, -0.005175, -0.005678]`) | **`-0.005532 ± 0.000869`** (`[-0.004534, -0.005942, -0.006120]`) |
| `cond - agnostic` (`h1_static`) | `-0.000490 ± 0.001885` (`[+0.000816, -0.002651, +0.000364]`) | `+0.002094 ± 0.003219` (`[+0.003826, -0.001619, +0.004076]`) |
| `shuffled - cond` (`val_loss`) | **`+0.002340 ± 0.001237`** (`[+0.002796, +0.000940, +0.003284]`) | `-0.000288 ± 0.000360` (`[-0.000187, +0.000011, -0.000687]`) |
| `shuffled - cond` (`h1_dynamic`) | **`+0.002059 ± 0.001080`** (`[+0.002410, +0.000847, +0.002920]`) | **`+0.001776 ± 0.000726`** (`[+0.002213, +0.000938, +0.002176]`) |
| `shuffled - cond` (`h1..h4` on `val_sampler`) | `h1:+0.001456`, `h2:+0.002521`, `h3:+0.003370`, `h4:+0.004141` (`3/3` seeds) | `h1:-0.001047`, `h2:-0.000016`, `h3:+0.000624`, `h4:+0.000992` |

### B.5 Per-Action 1-Step & Rollout Losses at `step = 600` (Mean ± Std across `3` Seeds)

| Action | `val_sampler` `h1` (`cond` vs `agn`) | `val_sampler` Rollout (`cond` vs `agn`) | `cf_anchor` `h1` (`cond` vs `agn`) | `cf_anchor` Rollout (`cond` vs `agn`) |
|---|---:|---:|---:|---:|
| `left` | **`0.004396 ± 0.000631`** vs `0.007721 ± 0.000700` | **`0.005908`** vs `0.010546` | **`0.005180 ± 0.000724`** vs `0.008935 ± 0.000380` | **`0.006616`** vs `0.011347` |
| `right` | **`0.005065 ± 0.000650`** vs `0.007374 ± 0.001017` | **`0.007974`** vs `0.015222` | **`0.005909 ± 0.000864`** vs `0.008647 ± 0.001316` | **`0.005625`** vs `0.010034` |
| `forward` | **`0.003184 ± 0.000445`** vs `0.005321 ± 0.001452` | **`0.004847`** vs `0.008538` | **`0.003626 ± 0.000538`** vs `0.005941 ± 0.001686` | **`0.004422`** vs `0.007786` |
| `pickup` | **`0.003610 ± 0.000791`** vs `0.006704 ± 0.002181` | **`0.006326`** vs `0.011778` | **`0.002738 ± 0.000705`** vs `0.004245 ± 0.000587` | **`0.004319`** vs `0.007248` |
| `drop` | **`0.005717 ± 0.001496`** vs `0.009673 ± 0.000364` | **`0.007794`** vs `0.013247` | **`0.003529 ± 0.000752`** vs `0.005895 ± 0.000598` | **`0.004936`** vs `0.008792` |
| `toggle` | **`0.018830 ± 0.003598`** vs `0.048820 ± 0.014724` | **`0.021042`** vs `0.044260` | `0.018481 ± 0.008324` vs **`0.013225 ± 0.002836`** | `0.019196` vs **`0.013485`** |
| `done` | **`0.001912 ± 0.000271`** vs `0.003466 ± 0.000971` | **`0.003390`** vs `0.006468` | **`0.001912 ± 0.000271`** vs `0.003466 ± 0.000971` | **`0.003390`** vs `0.006468` |

*Static vs. dynamic `toggle` diagnostic (`cf_anchor` at step `600`):* Across the `17/20` states where `toggle` produces zero pixel change, `action_conditioned` `static toggle h1` is `0.021078` (Seed 42), `0.007701` (Seed 43), and `0.026486` (Seed 44), whereas `action_agnostic` `static toggle h1` is `0.002415` (Seed 42), while on the `3/20` dynamic door-opening states `action_conditioned` achieves `0.019248` vs `action_agnostic` `0.072609`.

### B.6 Counterfactual Action Ranking Accuracy (`20` Held-Out States, Mean ± Std)

| Condition | Pairwise All (`o'^(a)!=o'^(b)`, chance `0.500`) | Pairwise Margin (`L[b,a]-L[a,a]`) | Pairwise `dyn_dyn` | Pairwise `dyn_stat` | Distinct Rep Top-1 (chance `0.2500`) | Distinct Rep MRR | Distinct Dyn-Only Top-1 (chance `0.3375`) | Full 7-Way Top-1 (`0.1429`) / Equiv (`0.3816`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_init` | `0.4967 ± 0.0066` | `-0.000013` | `0.4903` | `0.4986` | `0.2439 ± 0.0106` | `0.5132` | `0.3167` | `0.1405` / `0.2119` |
| `action_agnostic` (tie rate `1.0`) | `0.5000 ± 0.0000` (`0.000` strict) | `0.000000` | `0.5000` | `0.5000` | `0.2500 ± 0.0000` | `0.5183` | `0.3375` | `0.1429` / `0.3816` |
| `cond` (`step 100`) | `0.5979 ± 0.0125` | `+0.000209` | `0.6763` | `0.5748` | `0.3794 ± 0.0431` | `0.6273` | `0.4944` | `0.2214` / `0.4405` |
| `cond` (`step 300`) | **`0.6304 ± 0.0186`** | `+0.001020` | `0.7029` | **`0.6090`** | **`0.4206 ± 0.0355`** | **`0.6435`** | **`0.5181`** | **`0.2762`** / **`0.4881`** |
| `cond` (`step 600`) | `0.6150 ± 0.0296` | **`+0.001610`** | **`0.7077`** | `0.5876` | `0.4069 ± 0.0667` | `0.6304` | `0.4972` | `0.2643` / `0.4690` |

- Per-seed step-600 `action_conditioned` pairwise accuracy: `0.6304` (`42`), `0.6337` (`43`), `0.5809` (`44`); `dyn_dyn`: `0.7029` (`42`), `0.7319` (`43`), `0.6884` (`44`); `distinct_rep` top-1: `0.4725` (`42`), `0.4092` (`43`), `0.3392` (`44`).

### B.7 Prediction Separation from Identical `s_0` & Latent Variance Diagnostics

| Condition (`step`) | `cf` Rollout `[a,2,0,2]` Pairwise L2 (`h1..h4`) | `cf` Rollout Cos Dist (`h1..h4`) | Repeated `[a,a,a,a]` Pairwise L2 (`h1..h4`) | Repeated `[a,a,a,a]` Across-Action Std (`h1..h4`) | `val_sampler` `latent_var_mean` | `val_sampler` `cross_obs_var` | `ActionEncoder` Cos / L2 |
|---|---|---|---|---|---:|---:|---|
| `cond` (`100`) | `0.422, 0.415, 0.416, 0.426` | `0.00075, 0.00068, 0.00061, 0.00058` | `0.422, 0.843, 1.264, 1.685` | `0.0257, 0.0513, 0.0769, 0.1026` | `0.007316` | `0.056887` | `0.5081` / `5.408` |
| `cond` (`300`) | `0.824, 0.744, 0.733, 0.740` | `0.00320, 0.00246, 0.00222, 0.00220` | `0.824, 1.530, 2.239, 2.949` | `0.0568, 0.1060, 0.1549, 0.2038` | `0.052835` | `0.093430` | `0.5205` / `7.545` |
| `cond` (`600`) | **`0.917, 0.862, 0.840, 0.842`** | **`0.00503, 0.00445, 0.00407, 0.00401`** | **`0.917, 1.713, 2.482, 3.240`** | **`0.0661, 0.1239, 0.1791, 0.2334`** | `0.057183` | `0.094778` | `0.5156` / `7.692` |
| `agn` (`100..600`) | `0.000, 0.000, 0.000, 0.000` | `0.00000, 0.00000, 0.00000, 0.00000` | `0.000, 0.000, 0.000, 0.000` | `0.0000, 0.0000, 0.0000, 0.0000` | `0.053235` (`600`) | `0.097971` (`600`) | `1.0000` / `0.000` |

---

## 7. Phase 5 — Honest Diagnosis

1. **Does the current predictor use action information?**  
   **Yes — clearly and reproducibly.** On Protocol B, `val_sampler` `shuffled - cond` grows monotonically (`+0.000510` -> `+0.001646` -> `+0.002340 +/- 0.001237` at step `600`, positive on `3/3` seeds, `+32.7%` relative error increase). Action separation from identical `s_0` reaches `0.917` pairwise L2 at `h1` (`3.240` at `h4` for repeated actions, `5.6x` larger than Protocol A's `0.163`), and dynamic-vs-dynamic counterfactual pairwise accuracy reaches `0.7077 +/- 0.0221` (`0.500` chance).

2. **Does action conditioning improve prediction accuracy over `action_agnostic`?**  
   **Yes on `val_sampler` (`3/3` seeds) and dynamic transitions (`3/3` seeds), with a state-conditional caveat on static `toggle` probes.** At step `600` on `val_sampler`, `action_conditioned` beats `action_agnostic` by **`-0.006180 +/- 0.000743` (`-46.4%`)** across all `3/3` seeds and all `7/7` actions. On `cf_anchor` `h1_dynamic` (`n=62`), `action_conditioned` beats `action_agnostic` by **`-0.005532 +/- 0.000869` (`-46.6%`)** on `3/3` seeds. However, on `cf_anchor` `h1_static` (`n=78`), `action_conditioned` is worse (`0.005566` vs `0.003472`) because it applies a large `toggle` shift even on the `17/20` non-door states (`static toggle h1 = 0.0077–0.0265`).

3. **Does it improve only certain horizons?**  
   **No.** On `val_sampler`, `action_conditioned` improves over `action_agnostic` at every horizon and widens monotonically (`h1: -0.003938`, `h2: -0.006305`, `h3: -0.008532`, `h4: -0.011758`), and `shuffled - cond` also grows monotonically (`+0.001456`, `+0.002521`, `+0.003370`, `+0.004141`, `3/3` seeds). On `cf_anchor`, `action_conditioned` beats `action_agnostic` at all 4 horizons (`h1: -0.001283`, `h2: -0.003356`, `h3: -0.002886`, `h4: -0.005153`).

4. **Is the action encoder learning distinguishable representations?**  
   **Yes.** Off-diagonal cosine similarity across `u_0..u_6` drops from `0.727` (Protocol A) to `0.5156 +/- 0.0545` (Protocol B step `600`), with mean pairwise L2 distance `7.6916 +/- 0.2311`.

5. **Is the predictor still ignoring actions, or what is limiting counterfactual accuracy?**  
   **It is no longer ignoring actions; the bottleneck has shifted to (a) spatially global, state-unconditional action bias and (b) latent rank compression:**
   - Because `ActionConditionedPredictor.step` broadcasts `(gamma, beta)` globally across all `10x10` spatial tokens, and `train_sampler` pairs `toggle` with door-opening `71.37%` of the time, the predictor learns an unconditional `toggle` shift that fires even when no door is present (`cf_anchor` `toggle` is `85%` static). This explains why Protocol A (`zero_shot_seed42`, trained where `toggle` was `97.2%` static) scored higher on `dyn_stat` pairs (`0.7949` vs `0.5876`) while Protocol B scored substantially higher on `dyn_dyn` pairs (`0.7077` vs `0.6159`).
   - Meanwhile, `effective_rank` drops to `4.332 +/- 0.366` (`val_sampler`) and `2.678 +/- 0.264` (`20` unique `s_0`) by step `600` (`0` formal collapse warnings above `1.5`, but heavily concentrated variance) because `560` training episodes come from only `80` repeated map layouts.

6. **Did the balanced dataset solve the Phase 1 bottleneck, and what residual skew remains?**  
   **Substantially yes for `s_0` counterfactual evaluation (`44.7%` dynamic probes, `14` goal completions, `4.13` distinct outcomes/state), but `ReplaySequenceSampler` re-introduces prefix skew during training:** sliding windows over the `560` branch episodes repeat each BFS prefix `7x`, making `train_sampler` `77.28%` dynamic with over-represented `left` (`1,628`), `forward` (`1,792`), dynamic `pickup` (`84.70%`), and dynamic `toggle` (`71.37%`), while `done` represents only `1.66%` (`80/4,828`).

---

## 8. Verdict & Justified Minimal Recommendations

- **Final Verdict:** **`partially demonstrated`** — Controlled balanced training on `MiniGrid-DoorKey-5x5-v0` across `3` seeds establishes a clear, reproducible predictive gain for `action_conditioned` over both `action_agnostic` (`-46.4%` `val_sampler` loss, `-46.6%` counterfactual `h1_dynamic` loss, `3/3` seeds) and `action_shuffled` (`+32.7%` loss increase on `val_sampler`, `3/3` seeds) as well as above-chance dynamic counterfactual discrimination (`0.7077` pairwise `dyn_dyn`). However, state-unconditional action shifting on `toggle` (`static h1` regression vs. `action_agnostic`), moderate overall counterfactual top-1 (`0.4069` vs `0.250` chance), and low effective rank (`4.33`) prevent claiming full state-conditional counterfactual accuracy.

- **Justified Minimal Recommendations (Strictly Grounded in Controlled Results):**
  1. **Train on deduplicated/balanced anchor transitions rather than `7x`-repeated BFS prefixes:** Training `ReplaySequenceSampler` directly on the `560` counterfactual episodes inflated `toggle` (`71.4%` dynamic) and `pickup` (`84.7%` dynamic) relative to uniform state-action branches (`15%` dynamic) and compressed `effective_rank` (`4.33`) via `80` repeated layouts; sampling or weighting counterfactual anchor windows (`s_0` branches) alongside diverse random-layout episodes will eliminate prefix duplication and calibrate static vs. dynamic action priors.
  2. **Gate action modulation on local visual state (or add spatially conditional FiLM/cross-attention in future M2.1 work):** The single clearest counterfactual error mode is `pred(s, toggle)` shifting latent state on `85%` of held-out `s_0` states where no closed door is in front of the agent; gating action effects on `(z_t, a_t)` rather than additive/global `FiLM(a_t)` alone directly addresses state-conditional preconditions (`pickup`/`drop`/`toggle`/`blocked forward`).
