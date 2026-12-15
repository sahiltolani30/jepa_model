# ACWL — Complete Project Knowledge Transfer, Implementation Audit & Technical Handoff

**Repository:** `https://github.com/sahiltolani30/jepa_model.git`  
**Audit Branch / Commit:** `main` @ `e7f22d2` (synced with `origin/main`)  
**Audit Date:** 2026-12-15  
**Test Suite Verified in This Session:** `.venv/bin/pytest -v -W error` -> **`143 passed in 60.01s`** (`0` failures, `0` warnings, `0` skipped across `19` test files)  

---

## Executive Summary

**ACWL (Action-Conditioned World Learner)** is a pixel-only research prototype investigating whether an agent can learn predictive latent dynamics from raw RGB observations and discrete actions, retain and retrieve specific past `(state, action, outcome)` experiences without hardcoding game rules, and eventually plan and discover environment mechanics.

Today on `main` (`e7f22d2`), the repository has completed **M0** (contracts, toy env, sharded replay storage), **M1** (MiniGrid RGB adapter with pre-reset capture), **M2** (1.12M-parameter custom CNN encoder + causal temporal context + action-conditioned FiLM dynamics predictor + EMA target encoder + controlled counterfactual dataset), and **M3 Phase A code & unit tests** (`M3.1–M3.4`: spatial memory keys, surprise scoring, `EpisodicMemoryStore`, `MemoryRetriever`, `MemoryConditionedBridge`, `MemoryAugmentedWorldModel`, `M3Trainer`, and 7-condition ablation runner). All **143 unit/integration/safety tests pass** on Apple M5 CPU and MPS.

**What is NOT yet complete:** (1) the full 600-step, 3-seed **M3 Phase A MiniGrid ablation run** has **not** been executed yet (only smoke-tested); (2) **M4–M8** (reward/termination/value heads, MPC/CEM planners, ensemble uncertainty, object-centric mechanics discovery, Crafter, Atari, and continuous drone control) have **no implementation code**; and (3) **no external pretrained foundation models** (DINOv2, V-JEPA, Qwen3-VL, DreamerV3, TD-MPC2, W&B) are installed, imported, or used anywhere in ACWL.

---

## PART 1 — Project Purpose and Research Objective

### 1. Core Research Framing (`docs/00_PROJECT_BRIEF.md`)
1. **Problem solved:** Enable a pixel-only agent to learn how its actions change visual environments from interaction, without receiving privileged simulator state (`image` grids, coordinates, object IDs, hidden rules) or hardcoded domain mechanics.
2. **Central research hypothesis (`docs/00_PROJECT_BRIEF.md` §3):**
   - **H1 (Action-conditioned prediction):** Conditioning on the true action sequence predicts future target-encoder latents better than persistence and action-shuffled controls on held-out trajectories.
   - **H2 (Mechanic evidence):** Controlled interventions allow inferring action-effect relationships and predicting outcomes on unseen states.
   - **H3 (Adaptation benefit):** Source pretraining improves sample efficiency on held-out target layouts/tasks over matched from-scratch baselines.
   - **H4 (Planning utility):** Planning through the learned world model improves task return/success over random and model-free baselines under matched interaction budgets.
3. **Target future capabilities:** Learn latent dynamics, immediate reward/termination/value signals (`M4`), uncertainty-aware planning (`M5`), causal object-interaction mechanics (`M6`), and transfer to Crafter (`M7`), Atari, and continuous drone control (`M8`).
4. **Why an action-conditioned world model:** Predicting future latent states conditioned on candidate actions enables counterfactual evaluation ("what happens if I take `toggle` vs `forward` here?") and multi-step MPC planning without environment resets.
5. **Why latent prediction instead of pixel reconstruction (`docs/02_MATHEMATICAL_SPEC.md` §4):** Predicting stop-gradient EMA target representations avoids spending capacity on background pixel texture and focuses capacity on state changes.
6. **Why memory, exploration, and planning are required:**
   - *Episodic memory (M3)* counters parametric averaging/over-generalization (e.g., M2's unconditional `toggle` bias) by recalling concrete prior `(state, action) -> outcome` deltas.
   - *Exploration / interventions* are needed because uniform `RandomAgent` rollouts rarely unlock doors (`0/60` completions in MiniGrid `DoorKey-5x5`, `65.7%` pixel-identical steps).
   - *Planning (M4–M5)* converts predictive accuracy into goal-directed behavior.
7. **ACWL vs. standard RL:** Model-free RL maps observations directly to actions/values; ACWL separates environment representation + action-conditioned dynamics (`WorldModel`) from future reward/value/planning heads (`M4+`), enabling offline counterfactual probing and transfer.
8. **ACWL vs. passive video prediction:** Video predictors model `P(o_{t+1} | o_{<=t})` without explicit action intervention; ACWL conditions every rollout step autoregressively on candidate actions `A_eta(a_{t+k})` so distinct actions produce divergent predictions from identical starting states.
9. **Convincing evidence ACWL works:** Outperforming persistence, action-agnostic, and action-shuffled baselines across multiple seeds on held-out dynamic and counterfactual transitions (`M2/M3`), followed by calibrated reward/value heads beating random and PPO baselines under matched step budgets (`M4`), and positive transfer on Crafter 22 achievements (`M7`).
10. **Generalization to an unfamiliar environment:** Zero-shot or faster sample-efficient adaptation on held-out layouts/rules/environments (`MiniGrid` -> `Crafter`) measured against matched from-scratch baselines, with zero privileged leakage.

### 2. Concrete Example: Discovering "Key Unlocks Door" Without Hardcoded Rules
- **Intended target behavior:** When the agent faces a locked door while carrying a key and executes `toggle`, it observes the door open (`obs_frame_id != next_obs_frame_id`, high prediction surprise). `EpisodicMemoryStore` records the spatial key `(door + key context, toggle) -> outcome_delta(door_opened)` alongside negative no-change memories `(wall, toggle) -> 0`. On a held-out layout, `MemoryRetriever` matches the door/key precondition and `MemoryConditionedBridge` shifts the predicted latent toward door-opening only when preconditions match; later in `M4–M6`, MPC chooses `pickup -> move -> toggle` and causal intervention tests isolate the mechanic `(agent, toggle, door, carrying_key) -> opened`.
- **Intended vs. Implemented Today:**
  - *Implemented today:* Pixel-only MiniGrid adapter, `WorldModel` dynamics learning (`partially demonstrated` on `DoorKey-5x5`), counterfactual `starting_state_id` dataset generator, and `M3 Phase A` episodic memory code + smoke tests.
  - *Not implemented today:* Full 600-step M3 benchmark results, reward/termination/value heads, MPC planner, causal slot/mechanic discovery, or Crafter/Atari/drone adapters.

---

## PART 2 — Complete Chronological Development History

| Milestone | Objective | Original Design | Actual Implementation | Key Decisions | Experiments & Evidence | Outcome | Remaining Gaps |
|---|---|---|---|---|---|---|---|
| **M0** (`fa54521`..`22f70db`, PR `#1`) | Environment contracts, deterministic toy env, safe replay storage | Gymnasium 5-tuple API, pixel-only `AgentObservation`, JSON/compressed frames | `contracts/{types,validation}.py`, `envs/{base,toy_env}.py`, `agents/random_agent.py`, `data/{collector,storage}.py`, `schemas/transition.schema.json` | Replaced legacy `frames.npz` with offset-indexed sharded `.bin` (`packed_zlib`/`mmap`); composite `EpisodeKey=(env_id,run_id,episode_id)`; staged atomic `save()` | Audits `M2_READINESS_AUDIT.md`, `M2_FINAL_GO_NO_GO_AUDIT.md`, `M2_FINAL_CLEANUP_INDEPENDENT_AUDIT.md`; `test_contracts`, `test_toy_env`, `test_collector_and_storage`, `test_leakage_audit` | **Completed** (merged in PR `#1`) | Continuous actions deferred to M8 |
| **M1** (`e56c4ca`..`22f70db`, PR `#1`) | Pixel-only MiniGrid adapter | `MiniGrid-DoorKey-5x5-v0` RGB-only via `render_mode="rgb_array"` | `envs/minigrid_env.py`, `CapturePreResetWrapper` preserving terminal frames on autoreset | Runtime `ActionSpaceSpec.from_gym_space`; stripped `image`/`direction` to `PrivilegedDiagnostics`; blocked post-reset `outer_info` goal leakage | `tests/test_minigrid_adapter.py` (13 tests) | **Completed** (merged in PR `#1`) | Random exploration misses late-episode goal states |
| **M2** (`0f65094`..`a320131`, PR `#2` `bce2e43`) | Visual encoder, causal context, EMA target, action-conditioned predictor & training pipeline | Custom CNN + `C_psi` + `P_rho` + EMA `E_xi` + `A_eta` + `F_theta` (`L_pred + L_1step + L_repr_reg`) | `models/{encoder,action_encoder,dynamics,world_model}.py`, `training/{losses,ema,metrics,checkpoint,dataset,trainer,experiment}.py`, `data/counterfactual.py` | Deferred `F_theta` from M3 into M2 vertical slice; replaced `float64` casts with `_accum_dtype` for Apple MPS (`5.78x` speedup); added counterfactual BFS generator (`100` states / `700` branches) | `M2_IMPLEMENTATION_REPORT.md` (100 CPU steps), `M2_ACTION_CONDITIONING_EVALUATION.md` (60 ep / 300 steps), `M2_CONTROLLED_ACTION_EVALUATION.md` (600 MPS steps, 3 seeds); `test_m2_*` (31 tests) | **Completed (Code) / Partially Demonstrated (Research)** | Unconditional `toggle` bias on non-door states (`static toggle h1 = 0.0077–0.0265`); low rank (`4.33`) |
| **M3 Phase A** (`f5f6533`..`da77d2a`, PR `#3` `e7f22d2`) | Episodic memory to cure M2's unconditional `toggle` bias & store experiences | V1 proposed pooled keys, `float16` deltas, `WorkingMemoryBuffer`, and `M2Trainer` reuse | **V3.1+V3.2 specs** + `src/acwl/memory/*`, `src/acwl/models/memory_{bridge,world_model}.py`, `src/acwl/training/m3_{dataset,trainer,experiment}.py`, `configs/m3_minigrid_phase_a.yaml` | **V1->V2:** Replaced pooled keys with `2x2`/`4x4` spatial keys, `float32`, strict `starting_state_id` sibling guard, deferred `WorkingMemoryBuffer` to Phase B.<br>**V3–V3.2:** Unified space `S=LayerNorm(E_xi)`, locked `k0_only` & `freeze_base_model=True` (Mode 1), MPS-safe `safe_masked_softmax`, R1–R6 guards | `tests/test_m3_*.py` (52 unit/parity/leakage/safety/smoke tests); `M3_PHASE_A_EVALUATION.md` | **Code & Tests Completed; Full Benchmark Pending** | Full 600-step 3-seed run not yet executed; `config.py:563` allows `surprise_ema_decay == 1.0` |
| **M4–M8** | Planning, mechanics discovery, Crafter, Atari, Drone | Defined in `docs/01`–`06` | **Not implemented** (`0` source files) | Delayed until M3 Phase A empirical benchmark finishes | None | **Not Started** | Missing `crafter`, `ale_py`, `stable_baselines3`, drone sim |

---

## PART 3 — Complete Implementation Inventory

### A. Environment and Interaction (`src/acwl/envs/`, `src/acwl/contracts/`, `src/acwl/agents/`)

| Component & Path | Purpose & Internals | Inputs / Outputs | Callers / Dependencies | Pipeline Usage & Tests | Limitations |
|---|---|---|---|---|---|
| `AgentObservation`, `PrivilegedDiagnostics`, `EnvStep`, `ResetResult`, `ActionSpaceSpec`, `TransitionRecord` ([types.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/contracts/types.py)) | Frozen dataclasses enforcing read-only contiguous `uint8 [H,W,3]` RGB, strict non-bool int/float validation, and discrete `ActionSpaceSpec` mapping. | `AgentObservation.to_model_input(include_goal)` outputs `{"rgb": ndarray}` (+ optional `"goal"`), stripping `episode_id`/`step_id`. | Used by all adapters, `RandomAgent`, `RolloutCollector`, `EpisodeReplayStore`; depends on `gymnasium`, `numpy`. | Active; covered by `test_contracts.py` (16) & `test_leakage_audit.py` (6). | `ActionSpaceSpec` & `TransitionRecord.action_native` support `Discrete` ints only (not continuous drone vectors). |
| `validation.py` ([validation.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/contracts/validation.py)) | Validates transition JSON metadata against `schemas/transition.schema.json` (`Draft202012Validator`) and checks `assert_no_privileged_leakage`. | Metadata dict -> validated dict or `jsonschema.ValidationError`. | `EpisodeReplayStore`, `RandomAgent`. | Active; `test_contracts.py`. | `action_native` schema rejects floats/arrays of floats. |
| `CapturePreResetWrapper`, `LegacyGymCompatibilityWrapper`, `GymnasiumPixelAdapter` ([base.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/envs/base.py)) | Normalizes reset/step APIs; `CapturePreResetWrapper` captures `final_rgb` & `final_diagnostics` before autoreset replaces state; handles `action_repeat` loop stopping early on episode end (`action_repeat` reflects executed steps); blocks post-reset `outer_info` goal leakage. | `step(action_token: int) -> EnvStep`; `reset(seed, episode_id) -> ResetResult`. | Subclassed by `ToyEnvAdapter`, `MiniGridPixelAdapter`. | Active; `test_minigrid_adapter.py` (13), `test_toy_env.py` (6). | `LegacyGymCompatibilityWrapper` exists for future `gym` envs (e.g., Crafter) but no legacy env is currently active. |
| `DeterministicToyEnv`, `ToyEnvAdapter` ([toy_env.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/envs/toy_env.py)) | Fast deterministic grid (`40x40x3` RGB default, `Discrete(4)`). | `step(0..3) -> (rgb, reward, term, trunc, info)`. | `build_env_adapter`, tests. | Active in tests (`test_toy_env.py` 6). | Synthetic 5x5 grid only. |
| `MiniGridPixelAdapter` ([minigrid_env.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/envs/minigrid_env.py)) | Wraps MiniGrid (`MiniGrid-DoorKey-5x5-v0`) strictly with `render_mode="rgb_array"` (`160x160x3`), queries `unwrapped.actions` dynamically, routes `image`/`direction` to `PrivilegedDiagnostics` only. | `step(token) -> EnvStep` (`AgentObservation` pixel-only). | `build_env_adapter`, `counterfactual.py`. | Active (`test_minigrid_adapter.py` 13). | `MiniGrid` `DoorKey` random exploration rarely solves door/goal. |
| `RandomAgent` ([random_agent.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/agents/random_agent.py)) | Uniform random policy checking `assert_no_privileged_leakage(obs)`. | `AgentObservation -> int` token `[0, n)`. | `RolloutCollector`, M2/M3 experiments. | Active. | Uniform random actions cause 65.7% static frames in MiniGrid. |

### B. Data Collection, Replay Storage, and Counterfactuals (`src/acwl/data/`)

1. **Transition Journey (Interaction -> Training Batch):**
   `MiniGridPixelAdapter.reset()` (`step_id=0`) -> `RandomAgent.act(obs)` -> `adapter.step(token)` increments `_step_id` and returns `EnvStep(next_obs)` -> `RolloutCollector.collect_episodes` ([collector.py:88](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/data/collector.py#L88)) calls `store.add_transition(step_id=obs.step_id, obs_rgb=obs.rgb, next_obs_rgb=step_res.observation.rgb, ...)` -> `EpisodeReplayStore` ([storage.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/data/storage.py)) deduplicates frames via `compute_frame_id(rgb)` (`sha256_<24hex>`) and writes `transitions.jsonl` + sharded `frames/shard_XXXXX.bin` (`packed_zlib` or `mmap`) atomically via staging + `fsync` + `os.replace`.
2. **Episode Splitting & Window Sampling:**
   `train_val_episode_key_split` splits by composite `EpisodeKey = (env_id, run_id, episode_id)` so multi-run `episode_id=0..` streams never collide. `ReplaySequenceSampler` ([dataset.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/dataset.py)) groups chains sorted by `step_id`, breaking at gaps, `terminated`, `truncated`, and `next_obs_frame_id != obs_frame_id`, and lazily loads frames via `store.get_frame()` (`max_cached_frames=512` LRU) into `M2SequenceBatch`. Mixed resolutions raise `ValueError` (`_assert_uniform_resolution`).
3. **Counterfactual Collection ([counterfactual.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/data/counterfactual.py)):**
   `discover_minigrid_starting_states` uses seeded BFS across 7 semantic buckets; `collect_minigrid_counterfactual_dataset` resets from `spec.seed` independently for each of the 7 actions, verifies `s0_obs_frame_id` + `s0_diag_hash` equivalence, executes `(a, 2, 0, 2)`, and writes `counterfactual_index.json` with disjoint train/val `starting_state_id`s. *(Note: `ReplaySequenceSampler` over those 560 train branch episodes repeats BFS prefixes 7x, causing `train_sampler` to be 77.3% dynamic vs 44.7% at `s_0`.)*

### C. M2 World Model (`src/acwl/models/`, `src/acwl/training/`)

**Forward Execution Trace (`WorldModel.forward` in [world_model.py:248-308](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/world_model.py#L248-L308)):**
1. **`preprocess_rgb_frames` ([encoder.py:29-56](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/encoder.py#L29-L56)):** `uint8 [B, K, 160, 160, 3]` -> `float32 [B*K, 3, 160, 160]` scaled to `[0.0, 1.0]`.
2. **`PixelEncoder` (`E_phi`, [encoder.py:59-176](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/encoder.py#L59-L176)):** 4 blocks of `Conv2d(k=4, s=2, p=1, bias=False) -> GroupNorm -> GELU` (`channels=(32, 64, 128, 128)`, stride `16`), `Conv2d(128, 128, k=1)`, flatten `(10, 10)` -> `LayerNorm(128)` -> `v_seq [B, K, 100, 128]`. (`40x40` toy env yields `(2, 2)`, `N=4`).
3. **`TemporalContextModule` (`C_psi` + `ProjectionHead` `P_rho`, [encoder.py:179-350](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/encoder.py#L179-L350)):** Zeroes left-padded frames (`context_mask`), adds learned `pos_embed`, adds linear-projected `prev_action_embeds` (`[B, K-1, 128]`) gated by `mask[:, :-1] & mask[:, 1:]`, runs 4-head causal attention from final index `K-1` over `0..K-1`, adds residual `v_seq[:, -1]`, and passes through `ProjectionHead` (2-layer GELU MLP + residual + `LayerNorm`) -> `z_context [B, 100, 128]`.
4. **`ActionEncoder` (`A_eta`, [action_encoder.py:20-135](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/action_encoder.py#L20-L135)):** Maps `rollout_actions [B, H]` (`int64`) via `Embedding(7, 64) -> Linear(64, 128) -> GELU -> Linear(128, 128)` -> `action_embeds [B, H, 128]`. When `action_agnostic=True`, broadcasts learned `agnostic_embed` instead.
5. **`ActionConditionedPredictor` (`F_theta`, [dynamics.py:32-161](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/dynamics.py#L32-L161)):** Autoregressive rollout `k = 0..H-1` starting from `z_hat = z_context`: `LayerNorm(D)` -> depthwise `3x3 Conv2d` spatial residual -> uniform FiLM modulation `h * (1 + gamma) + beta` from `action_embeds[:, k]` -> 2-layer MLP residual `z_hat + delta` -> `pred_latents [B, H, 100, 128]`.
6. **`encode_target` (`E_xi`, [world_model.py:150-165](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/world_model.py#L150-L165)):** Runs `target_encoder` (`.eval()`, `requires_grad=False`) under `torch.no_grad()` on `target_obs [B, H, 160, 160, 3]` -> detached `target_latents [B, H, 100, 128]`.
7. **Loss, Backprop, & EMA ([losses.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/losses.py), [trainer.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/trainer.py), [ema.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/ema.py)):** `masked_huber_prediction_loss` applies `F.layer_norm` to `pred` & detached `target`, computes Smooth-L1 (`beta=1.0`), averages over `[N, D]`, masks by `valid_mask [B, H]`, and aggregates with `w_k ∝ 1/k`; adds `one_step_weight * L_1step` + VICReg (`lambda_var=0.05`, `lambda_cov=0.01`) on `g_online = z_context.mean(dim=1)`. Clips gradients (`1.0`), steps `AdamW(lr=3e-4)`, updates `E_xi` via EMA (`tau=0.996`) with `_accum_dtype` (`float32` on MPS), and logs collapse diagnostics ([metrics.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/metrics.py)).

### D. Current M3 Implementation Status

- **Evolution Across Specs (`V1 -> V2 -> V3 -> V3.1 -> V3.2`):**
  - `M3_MEMORY_ARCHITECTURE_DESIGN.md` (**V1**) proposed global mean-pooled keys, `float16` deltas, a `WorkingMemoryBuffer` (`W_max=64`), and reusing `M2Trainer` directly.
  - `M3_INDEPENDENT_ARCHITECTURE_REVIEW.md` flagged 5 critical/major defects (V1's pooled key lost spatial preconditions; `float16` lost `1e-4` counterfactual margins; `M2Trainer` didn't forward isolation metadata; counterfactual siblings share `starting_state_id`; `WorkingMemoryBuffer` duplicated `TemporalContextModule`).
  - **V2** (`M3_MEMORY_ARCHITECTURE_DESIGN_V2.md`) introduced `2x2`/`4x4` spatial keys, `float32`, R3 sibling/clone barriers, `zeroed_memory_bridge` & `action_mismatch_retrieval` controls, and deferred `WorkingMemoryBuffer` to Phase B.
  - **V3** unified all keys/queries/deltas into canonical $\mathcal{S} = \text{LayerNorm}_D(\text{Im}(E_\xi))$, added `safe_masked_softmax`, locked Mode-1 frozen backbone (`freeze_base_model=True`), and corrected RAM budgets (`26.02 MiB` for `g_k=2`, `50.02 MiB` for `g_k=4`).
  - **V3.1 & V3.2** froze all 11 Python interfaces, locked Phase A to `k=0` retrieval (`k0_only`), fixed `safe_masked_softmax` `finfo.min`/arbitrary-`dim`/empty-dim bugs, defined exact R1 scoring & tie-breaks, exact R2 5-step add/merge/diversity eviction, reconciled R3 MPS/CPU device rules, anchored R4 `step_ids[:, 0]` semantics, corrected R5 `float32` extreme-logit tests, and locked R6 `split_tag="online"` opt-in policy.

- **Actual Code Status of the 9 Planned M3 Components (All Implemented in `src/acwl/` + Unit/Smoke Tested):**

| Component | Repository Path & Line Count | Implementation Status | Verified Scope |
|---|---|---|---|
| `EpisodicMemoryRecord` | [episodic.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/memory/episodic.py) (`1,643` lines total) | **Real working implementation** | Validated `float32` DTO, `"train"`/`"online"` split quarantine |
| `EpisodicMemoryStore` | [episodic.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/memory/episodic.py) | **Real working implementation** | R2 merge/admission/diversity eviction, CPU `outcome_delta_keys`, atomic `save`/`load`, `clear_online_records()` (`test_m3_memory_store.py`) |
| `MemoryRetriever` | [retriever.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/memory/retriever.py) (`813` lines) | **Real working implementation** | R1 scoring, deterministic tie-break, `k0_only` lock, R3/R4/R6 masks, `safe_masked_softmax` (`test_m3_leakage.py`, `test_m3_safety.py`) |
| `SurpriseScorer` | [surprise.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/memory/surprise.py) (`180` lines) | **Real working implementation** | Canonical `S` Huber error + per-env running stats (`update_stats=False` eval safe) |
| `M3SequenceBatch` | [m3_dataset.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/m3_dataset.py) (`635` lines total) | **Real working implementation** | 15-field causal batch + `to_query_metadata(for_training=False)` stripping `target_frame_ids` (`test_m3_dataset.py`) |
| `M3ReplaySampler` | [m3_dataset.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/m3_dataset.py) | **Real working implementation** | Sorted `EpisodeKey` chains + counterfactual split validation |
| `MemoryConditionedBridge` | [memory_bridge.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/memory_bridge.py) (`188` lines) | **Real working implementation** | Explicit `safe_masked_softmax` cross-attn (no `nn.MultiheadAttention`), exact `max_abs_diff == 0.0` bypass (`test_m3_bridge_parity.py`) |
| `MemoryAugmentedWorldModel` | [memory_world_model.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/memory_world_model.py) (`599` lines) | **Real working implementation** | Mode-1 frozen backbone, `k0_only` rollout, 4 eval modes, `load_m2_backbone` (`test_m3_alignment.py`, `test_m3_bridge_parity.py`) |
| `M3Trainer` & `m3_experiment` | [m3_trainer.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/m3_trainer.py) (`966` L), [m3_experiment.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/m3_experiment.py) (`855` L) | **Real working code (smoke-tested only)** | `train_step`, `.eval()` immutability, val-only calibration, 7-condition runner (`test_m3_trainer.py`, `test_m3_experiment.py`; full 600-step benchmark NOT yet run) |

### E. M4 and Later Roadmap (Planned Only — Zero Code Exists)

> **Documentation Contradiction Note (Part 12 Rule 6):** The prompt's Part 3.E lists `M4 = object-centric/mechanics discovery` and `M5 = reward/value/termination & planning`, whereas the repository's authoritative `docs/06_IMPLEMENTATION_PLAN.md` and `docs/01_ARCHITECTURE.md` define the reverse order (`M4 = reward/value/termination & random-shooting MPC`, `M5 = CEM & uncertainty`, `M6 = mechanics discovery`). Repository docs represent the active roadmap:
- **M4 (`docs/06`):** `R_omega` (Huber reward), `T_chi` (BCE strictly on `terminated`), `V_omega` + `V_target` (truncation-aware n-step returns), and Random-Shooting MPC planner (`lambda_u=0`), compared against `RandomAgent` and PPO.
- **M5 (`docs/06`):** Categorical CEM planner and calibrated ensemble disagreement `U_{t+k}` (`lambda_u > 0`).
- **M6 (`docs/06`):** Optional object-centric slot tracking and causal intervention hypothesis learner `(subject, action, object, context, effect, confidence, evidence_ids)` with no-object ablation.
- **M7 (`docs/06`):** Crafter (`CrafterReward-v1`, `64x64x3` RGB, 17 actions, 22 official achievements + geometric-mean score) and source-to-target transfer evaluation.
- **M8 (`docs/06`):** Atari (documented ALE wrappers/ROMs) and continuous-action drone control (requiring continuous `ActionSpaceSpec`, float `action_native`, continuous `A_eta`, and Gaussian/continuous CEM).

---

## PART 4 — Complete Data and Execution Flow

### 1. Current Implemented Architecture (M0–M3 Code)

```mermaid
flowchart TB
    ENV["MiniGrid / ToyEnv (render_mode=rgb_array + CapturePreResetWrapper)"] -->|"AgentObservation (uint8 RGB) / EnvStep"| COL["RolloutCollector / Counterfactual BFS"]
    COL -->|"TransitionRecord + sha256 frame IDs"| STORE["EpisodeReplayStore (transitions.jsonl + frames/*.bin)"]
    STORE -->|"M2SequenceBatch / M3SequenceBatch"| SAMPLER["ReplaySequenceSampler / M3ReplaySampler"]

    SAMPLER -->|"context_obs [B,K,H,W,3]"| EPHI["Online PixelEncoder E_phi -> C_psi -> P_rho -> z_context"]
    SAMPLER -->|"rollout_actions [B,H]"| AETA["ActionEncoder A_eta -> action_embeds"]
    SAMPLER -->|"target_obs [B,H,H,W,3]"| EXI["Frozen EMA Target E_xi (no_grad) -> target_latents"]

    SAMPLER -->|"k=0 causal o_t via E_xi"| QKEY["project_spatial_key -> q_0 [B, D_k]"]
    QKEY --> RET["MemoryRetriever (R1-R6 masks + safe_masked_softmax)"]
    EM["EpisodicMemoryStore (float32, C_ep=4096)"] <-->|"Top-M RetrievedMemoryBatch"| RET

    EPHI --> STEP0["F_theta step k=0 -> z_hat_base_0"]
    AETA --> STEP0
    STEP0 --> BRIDGE["MemoryConditionedBridge (k=0 only, alpha_mem init=0)"]
    RET --> BRIDGE
    BRIDGE -->|"z_hat_mem_1 -> F_theta k=1..H-1"| PRED["pred_latents [B, H, N, D]"]

    PRED --> LOSS["masked_huber_prediction_loss (+ L_1step + VICReg)"]
    EXI --> LOSS
    LOSS --> OPT["AdamW + clip_grad_norm -> Bridge (M3 Mode 1) or Online (M2)"]
    OPT -->|"M2 only (0.0 in M3 Mode 1)"| EMA["EMA Target Update (xi <- tau*xi + (1-tau)*phi)"]
```

### 2. Intended Future ACWL Architecture (M4–M8 Unimplemented Target)

```mermaid
flowchart LR
    OBS_F["Future Envs (MiniGrid / Crafter / Atari / Continuous Drone)"] --> ADAPT_F["Domain Adapters (Discrete & Continuous)"]
    ADAPT_F --> WM_F["Latent World Model + Episodic/Working Memory (E_phi, C_psi, P_rho, F_theta, Bridge)"]
    WM_F --> SLOTS["M6 Object Slots & Causal Mechanic Hypotheses"]
    WM_F --> HEADS["M4 Reward R_omega, Termination T_chi, Value V_omega"]
    WM_F --> ENS["M5 Transition Ensemble Uncertainty U_(t+k)"]
    HEADS --> MPC["M4/M5 MPC Planner (Random Shooting / Categorical CEM / Continuous CEM)"]
    ENS --> MPC
    SLOTS --> MPC
    MPC -->|"a_t (first action only), replan t+1"| ADAPT_F
```

### 3. Single Training Step Call Sequence (`M3Trainer.train_step` vs `M2Trainer.train_step`)
- **M2 (`M2Trainer.train_step` in `trainer.py:237-318`):** Validates `M2SequenceBatch` -> `batch.to(device)` -> `world_model(context_obs, rollout_actions, target_obs, ...)` -> `compute_world_model_loss` (Huber + `1step` + VICReg) -> `backward()` -> verify `target_encoder` `grad is None` -> `check_finite_loss_and_grads` -> `clip_grad_norm_` -> `optimizer.step()` -> `ema_update(0.996)` -> `compute_latent_diagnostics` & `detect_collapse`.
- **M3 Mode 1 (`M3Trainer.train_step` in `m3_trainer.py`):** Validates `M3SequenceBatch` (`split_tag == "train"`) -> snapshots frozen `base_model` weights -> builds `MemoryQueryMetadata(for_training=True)` -> `MemoryAugmentedWorldModel.forward` computes `q_0 = project_spatial_key(encode_target(last_frame))`, queries `MemoryRetriever` at `k=0` only (`k=1..H-1` run pure `F_theta`), applies `MemoryConditionedBridge` -> `compute_world_model_loss` (`lambda_var=0.0, lambda_cov=0.0`) -> `backward()` -> updates **only `bridge.parameters()`** -> asserts `base_model` parameters unchanged bit-for-bit and `ema_update() == 0.0`.

---

## PART 5 — Research Experiments and Results

> **Verification Note:** Detailed per-seed JSONs/checkpoints for the M2 experiments reside in conversation scratch directories (`.../scratch/m2_eval/`, `.../scratch/m2_controlled/`) outside the tracked Git tree; the numbers below are verified directly against the committed repository reports (`M2_IMPLEMENTATION_REPORT.md`, `M2_ACTION_CONDITIONING_EVALUATION.md`, `M2_CONTROLLED_ACTION_EVALUATION.md`, `M3_PHASE_A_EVALUATION.md`).

| Experiment & Report | Dataset / Setup | Key Quantitative Results | Interpretation & Limitations |
|---|---|---|---|
| **1. Initial M2 Baseline** (`M2_IMPLEMENTATION_REPORT.md`, commit `0f65094`) | `MiniGrid-DoorKey-5x5-v0`, `16` random episodes (`13` train / `3` val), `100` CPU steps (`426.65s`), `batch_size=32`, `1,119,616` params | `random_init`: `0.182539`<br>`action_conditioned`: **`0.020151`** (`eff_rank=17.974`)<br>`action_agnostic`: **`0.019811`** (`eff_rank=14.030`)<br>`action_shuffled`: `0.020209` | **Negative/Inconclusive:** `action_agnostic` slightly beat `action_conditioned` on raw Huber loss due to short 100-step budget and heavy static frames. |
| **2. Expanded M2 Investigation** (`M2_ACTION_CONDITIONING_EVALUATION.md`, `0f65094`) | `60` random episodes (`6,000` transitions, `48` train / `12` val), `300` CPU steps (`batch_size=16`, 3 seeds `42,43,44`) + `20` counterfactual probes | **Dataset audit:** `65.7%` transitions (`63.9%` val) are pixel-identical; `0/60` solved goal; `forward` blocked `81.7%`, `toggle` changed `2.8%`, `done` `0%`.<br>**Step 300 mean:** `cond = 0.014576±0.001043` vs `agn = 0.014979±0.001753` (`shuf - cond = +0.000145±0.000094`, `3/3` seeds).<br>**Dynamic `h1` (`n=433`):** `cond 0.024032` vs `agn 0.025085` (`3/3` seeds).<br>**3-way counterfactual:** `0.467±0.168` (chance `0.333`). | **Verdict: `partially demonstrated`.** Real action signal on dynamic frames, but Seed 42 still favored `action_agnostic` overall and `cos_sim >= 0.9987` across actions. Identified `float64` MPS blocker. |
| **3. Controlled Counterfactual Eval** (`M2_CONTROLLED_ACTION_EVALUATION.md`, `a320131`) | MPS (`5.78x` speedup, `20m 50s` total), `100` BFS starting states (`80` train / `20` val, `700` branches, `4,828` train / `1,178` val windows), `600` steps (`batch_size=32`, 3 seeds) | **Protocol B (`step 600` `val_sampler`):** `cond = 0.007145±0.001204` vs `agn = 0.013325±0.001368` (**`-46.4%`**, `3/3` seeds) vs `shuf = 0.009485` (`+32.7%` error, `3/3` seeds).<br>**`cf_anchor` `h1_dynamic` (`n=62`):** `cond 0.009218` -> `0.006344` vs `agn 0.011876` (**`-46.6%`**).<br>**Counterfactual pairwise `dyn_dyn`:** `0.7077±0.0221` (chance `0.500`); **Distinct top-1:** `0.4069±0.0667` (chance `0.250`).<br>**Failure mode:** `static toggle h1 = 0.0077–0.0265` vs `agn 0.0024` (unconditional `toggle` bias on `17/20` non-door states); `effective_rank` compressed to `4.332` (`val_sampler`) / `2.678` (`s_0`). | **Verdict: `partially demonstrated`.** Balanced training proved strong action conditioning on dynamic transitions, but exposed spatially global FiLM `toggle` over-triggering and `7x`-repeated BFS prefix rank compression — directly motivating **M3 Episodic Memory**. |
| **4. M3 Phase A** (`M3_PHASE_A_EVALUATION.md`, `e7f22d2`) | `configs/m3_minigrid_phase_a.yaml` (`7` conditions, `3` seeds, `600` steps) | **Full benchmark NOT YET RUN** (`_Pending full run_`). Smoke test `tests/test_m3_experiment.py` passes (`2/2`). | No M3 empirical improvement can be claimed until full run executes. |

---

## PART 6 — External Model and Library Integrations

Verified by `.venv/bin/python` import inspection and `grep -rnE` across `src/`, `configs/`, and `pyproject.toml`:

| Component | Installed in `.venv`? | Imported in `src/`? | Used in Execution? | Trained / Fine-Tuned? | Evidence |
|---|---|---|---|---|---|
| **PyTorch** | **Yes** (`2.15.0`) | **Yes** | **Yes** (`CPU` & `MPS`) | Trains custom CNN, `C_psi`, `P_rho`, `A_eta`, `F_theta`, M3 `Bridge` | `pyproject.toml:14`, `src/acwl/models/*` |
| **Gymnasium** | **Yes** (`1.4.0`) | **Yes** | **Yes** | N/A | `pyproject.toml:9`, `src/acwl/envs/*` |
| **MiniGrid** | **Yes** (`3.3.0`) | **Yes** | **Yes** (`DoorKey-5x5`) | N/A | `pyproject.toml:11`, `minigrid_env.py:8` |
| **NumPy / PyYAML / jsonschema / pytest** | **Yes** (`2.4.6`, `6.0.4`, `4.26.0`, `9.2.0`) | **Yes** | **Yes** | N/A | `pyproject.toml:8-18` |
| **W&B (`wandb`)** | No (not in `pyproject.toml`) | **No** | **No** | **No** | `grep` returned `NO_EXTERNAL_MATCHES` |
| **DINOv2** | No | **No** | **No** | **No** | `grep` returned `NO_EXTERNAL_MATCHES` |
| **V-JEPA / V-JEPA 2.1** | No | **No** | **No** | **No** | `grep` returned `NO_EXTERNAL_MATCHES` (`00_PROJECT_BRIEF.md` §7 explicitly notes custom JEPA-inspired model) |
| **Qwen / Qwen3-VL** | No | **No** | **No** | **No** | `grep` returned `NO_EXTERNAL_MATCHES` (explicitly deferred in `00_PROJECT_BRIEF.md` §4) |
| **DreamerV3 / TD-MPC2** | No | **No** | **No** | **No** | `grep` returned `NO_EXTERNAL_MATCHES` |
| **Crafter / ALE (Atari) / Stable-Baselines3** | **No** | **No** | **No** | **No** | Missing in `.venv`; deferred to `M4`/`M7`/`M8` |

**Current Visual Backbone & Predictor:** Custom 4-block strided CNN (`PixelEncoder`, `channels=(32,64,128,128)`, `latent_dim=128`) + causal multi-head `TemporalContextModule` + 2-layer `ProjectionHead` + `ActionConditionedPredictor` (depthwise 3x3 Conv2d + FiLM + MLP residual), totaling `1,119,616` parameters in M2, optionally augmented by `MemoryConditionedBridge` in M3 Mode 1.

---

## PART 7 — Configuration, Compute, and Reproducibility

- **Runtime Environment (verified):** Python `3.11.16`, PyTorch `2.15.0`, Gymnasium `1.4.0`, MiniGrid `3.3.0`, NumPy `2.4.6`, PyYAML `6.0.4`, `jsonschema 4.26.0`, `pytest 9.2.0` (`uv.lock` present).
- **Hardware & Acceleration (Apple M5, macOS, 16 GiB RAM):**
  - `torch.backends.mps.is_available() == True`; `torch.cuda.is_available() == False` (CUDA path is untested).
  - **MPS Accommodations:** `accum_dtype` (`float32` on MPS vs `float64` elsewhere) in `world_model.py`, `ema.py`, `metrics.py`, `memory/ops.py`; separable bin-averaging `_adaptive_avg_pool_2d_safe` in `memory/keys.py:57-91` avoids PyTorch MPS non-divisible pooling `RuntimeError` (`10x10 -> 4x4`); `EpisodicMemoryStore` keeps `outcome_delta_keys` (`8.00 MiB`) on CPU.
  - **Memory Footprint:** M2 `WorldModel` weights `~4.3 MiB`; M3 `EpisodicMemoryStore` (`C_ep=4,096`) persistent RAM `~26.02 MiB` (`g_k=2`) or `~50.02 MiB` (`g_k=4`), plus `~8.2–11.0 MiB` peak runtime tensors (`B=32`).
  - **Measured Speed:** M2 600-step 3-seed protocol took `20m 50s` on MPS (`~0.25–0.30s/step`, `5.78x` faster than CPU `0.708s/step`).
- **Seeding & Checkpoints:** `seed_everything(seed)` (`seeding.py`) sets `PYTHONHASHSEED`, `random`, `numpy`, and `torch`; checkpoints (`checkpoint.py`) save model, optimizer, scheduler, RNG states, config, and split metadata atomically via temp + `fsync` + `os.replace`.

### Verified Repository Commands
```bash
# 1. Environment setup
uv sync

# 2. Run full test suite (strict warnings)
.venv/bin/pytest -v -W error

# 3. Collect MiniGrid / Toy random data (via config)
.venv/bin/python -m acwl.data.collector --config configs/m1_minigrid_random.yaml

# 4. Run M2 training & baseline evaluation
.venv/bin/python -m acwl.training.experiment --config configs/m2_minigrid.yaml

# 5. Run M3 Phase A 7-condition experiment (not yet executed at 600-step full scale)
.venv/bin/python -m acwl.training.m3_experiment --config configs/m3_minigrid_phase_a.yaml
```

---

## PART 8 — Testing and Engineering Quality

### Complete Test Suite (`19` files, `143 passed in 60.01s` verified in this session)

| Test File | Scope & Type | Key Scenarios Covered | Session Result |
|---|---|---|---|
| `test_contracts.py` (`16`) | Unit / Contract | `AgentObservation`, `ActionSpaceSpec`, strict int/float/bool/NaN/complex rejection, schema | **Passed (16/16)** |
| `test_toy_env.py` (`6`) | Unit / Env | `DeterministicToyEnv` determinism, `terminated` vs `truncated`, RGB isolation | **Passed (6/6)** |
| `test_minigrid_adapter.py` (`13`) | Integration / Env | MiniGrid RGB rendering, `CapturePreResetWrapper` autoreset, goal leak & invalid `env` guards | **Passed (13/13)** |
| `test_collector_and_storage.py` (`19`) | Storage / Persistence / Perf | Atomic save/overwrite/append, crash recovery, order-independent `EpisodeKey` chains, `mmap`/`packed_zlib` | **Passed (19/19)** |
| `test_leakage_audit.py` (`6`) | Security / Leakage | Mutating `PrivilegedDiagnostics` does not affect agent inputs; multi-run splitting | **Passed (6/6)** |
| `test_m2_models.py` (`7`) | Unit / Neural | Encoder/context/action/predictor shapes, causal mask, EMA isolation, rollout action sensitivity | **Passed (7/7)** |
| `test_m2_training.py` (`9`) | Unit / Training | Huber loss math, VICReg, non-finite checks, checkpoint resume parity, `.eval()` immutability | **Passed (9/9)** |
| `test_m2_integration.py` (`4`) | E2E Integration | `configs/m2_minigrid.yaml` smoke, CLI replay reuse & `--force-recollect`, `0.0` reload parity | **Passed (4/4)** |
| `test_m2_mps_compat.py` (`5`) | Hardware / MPS | CPU vs MPS `float32` accumulation, `_accum_dtype`, `WorldModel` + `M2Trainer` on MPS | **Passed (5/5)** |
| `test_m2_counterfactual.py` (`6`) | Data / Counterfactual | BFS starting states, equivalence verification, disjoint `starting_state_id` splits | **Passed (6/6)** |
| `test_m3_safety.py` (`10`) | Numerical / CPU+MPS | R5 extreme `float32` logits vs `float64` ref, dirty NaN/Inf, empty dim, `dim=1` | **Passed (10/10)** |
| `test_m3_memory_store.py` (`8`) | Unit / Persistence | Spatial key door-vs-wall separation, R2 dedup/conflict/diversity eviction, atomic save/load | **Passed (8/8)** |
| `test_m3_leakage.py` (`5`) | Adversarial Leakage | Sibling `starting_state_id` barrier, R4 `step_id >= t` boundary, `k0_only`, R6 `online` isolation | **Passed (5/5)** |
| `test_m3_config.py` (`12`) | Config Validation | `configs/m3_minigrid_phase_a.yaml` load, R6 `False` defaults, invalid `key_grid_size`/`scope` | **Passed (12/12)** |
| `test_m3_alignment.py` (`3`) | Unit / Representation | `k=0` identity (`cos >= 0.999999`), `k>=1` diagnostic vs random, Mode-1 `grad is None` | **Passed (3/3)** |
| `test_m3_bridge_parity.py` (`6`) | Unit / Parity | CPU+MPS `max_abs_diff == 0.0` vs M2 `WorldModel`, checkpoint parity, `alpha_mem=0` grads | **Passed (6/6)** |
| `test_m3_dataset.py` (`3`) | Unit / Dataset | `M3SequenceBatch` 15 fields, `for_training=False` stripping, counterfactual split check | **Passed (3/3)** |
| `test_m3_trainer.py` (`3`) | Unit / Training | Bridge-only updates, frozen `base_model`, `.eval()` immutability across 4 modes, val calibration | **Passed (3/3)** |
| `test_m3_experiment.py` (`2`) | E2E Smoke | All 7 M3 conditions, 3-way split artifacts, seed determinism | **Passed (2/2)** |
| `test_m3_remediation.py` (`8`) | Regression (R1–R10) | Multi-source merge provenance, trained val calibration, anchor-only counterfactual ranking & context check, static toggle metric, `force_insert`, counters/clock, R7 ranking, R8 unscaled KV+log prior (CPU+MPS), R9 bound, R10 3-way index consistency across flat/groups/nested samples | **Passed (8/8)** |

- **CI Configuration ([.github/workflows/ci.yml](file:///Users/harshitatolani/Sahil/ml/jepa/.github/workflows/ci.yml)):** Runs `pytest -v -W error` on `ubuntu-latest` (Python `3.11`) on `push` (`main`, `feat/**`) and `pull_request` (`main`). *(Note: Ubuntu CI exercises CPU only; Apple MPS tests require local Apple Silicon verification.)*
- **Key Engineering Risks:** (1) `M3_PHASE_A_EVALUATION.md` awaits real full-scale 600-step 3-seed numbers on the remediated 3-way split; (2) `RandomAgent` data skews heavily static (`65.7%`); (3) `M2` `effective_rank` compresses to `4.33` on repeated 80-layout counterfactuals.

---

## PART 9 — Current Git and Repository State

- **Base branch / commit:** `main` @ `e7f22d2` (`Merge pull request #3 from sahiltolani30/feat/m3-episodic-memory`)
- **Active remediation branch:** `fix/m3-remediation` (addresses R1–R10: bounded multi-source merge provenance & conservative retrieval isolation, trained bridge calibration on train split + val scoring, authentic `static_toggle_h1` and anchor-only `distinct_outcome_top1` with starting-context verification, strict `force_insert`, separated `hit_count`/`merge_count` and timestamps, monotonic global `store.logical_clock`, exact two-stage Top-M ranking without `min_valid - 1.0`, unscaled `K/V` with `+ log(weights)` attention prior, `surprise_ema_decay < 1.0` config bound, and consistent 3-way `starting_state_id`-disjoint `train`/`val`/`test` `counterfactual_3way_index.json` across flat `samples`, `groups`, nested `samples`, and top-level membership lists).
- **Remote tracking:** `origin/main` @ `e7f22d2`; merged feature branches `feat/m2-core-world-model` (`#2`) and `feat/m3-episodic-memory` (`#3`) were cleanly deleted.

---

## PART 10 — Component Decision Register

| Decision | WHAT & HOW | WHY | ALTERNATIVES & TRADE-OFF | EVIDENCE & STATUS |
|---|---|---|---|---|
| **Custom CNN vs. Pretrained Backbone** | 4-block `Conv2d` + `GroupNorm` + `GELU` (`PixelEncoder`, `1.12M` params). | Fast multi-seed M5 training & zero semantic prior leakage (`00` §4, `04` §1). | DINOv2 / V-JEPA / Qwen3-VL deferred; trades zero-shot visual priors for clean controllable dynamics. | `encoder.py`, `M2_CONTROLLED_ACTION_EVALUATION.md`. **Implemented & Experimentally Validated.** |
| **Latent Prediction vs. Pixel Recon** | Huber loss in normalized EMA `target_encoder` token space (`losses.py`). | Avoids reconstructing static background pixels (`02` §4). | Pixel MSE decoder rejected; risks representational collapse, mitigated by VICReg & diagnostics. | `losses.py`, `metrics.py`. **Implemented & Validated.** |
| **EMA Target Encoder** | `deepcopy` of `online_encoder`, `.eval()`, `requires_grad=False`, `tau=0.996`. | Stable slowly moving targets without target-side gradient collapse (`02` §2). | Stop-grad Siamese without EMA (`tau=0`); EMA adds smoothness at cost of `1` extra encoder copy. | `world_model.py`, `ema.py`. **Implemented & Validated.** |
| **Action-Conditioned FiLM Predictor** | `ActionEncoder` + depthwise 3x3 Conv + FiLM (`gamma, beta`) + MLP residual (`dynamics.py`). | Lightweight autoregressive action conditioning over `[N, D]` tokens. | Spatially global FiLM caused unconditional `toggle` bias; cross-attention / local gating deferred or bypassed via M3 bridge. | `dynamics.py`, `M2_CONTROLLED_ACTION_EVALUATION.md`. **Implemented; Partially Validated.** |
| **Counterfactual BFS Collection** | Independent reset + prefix replay + equivalence check across 7 actions (`counterfactual.py`). | Random rollouts had `65.7%` no-ops and `0` goal completions. | Pure random sampling; BFS adds setup cost and `7x` prefix overlap in sliding windows. | `counterfactual.py`, `test_m2_counterfactual.py`. **Implemented & Validated.** |
| **Spatial Memory Keys (`2x2`/`4x4`)** | `LayerNorm -> AdaptiveAvgPool2d(g_k) -> L2Norm` (`keys.py`) + `float32` deltas. | Global pooling erased local door/wall preconditions; `float16` corrupted `1e-4` margins. | Global mean pooling (`V1`) rejected; spatial keys cost `26–50 MiB` RAM for `4,096` entries. | `V2` R2, `keys.py`, `test_m3_memory_store.py`. **Implemented & Unit Tested.** |
| **Frozen M2 Backbone (`Mode 1`) + `k=0` Retrieval** | `freeze_base_model=True` + `retrieval_scope="k0_only"` (`memory_world_model.py`). | Prevents encoder drift/stale memory keys and eliminates `k >= 1` rollout-query mismatch. | Joint fine-tuning (`Mode 2`) and `all_k` deferred behind G1–G4 alignment gates (`V3_1` §2.2). | `V3`, `V3_1`, `memory_world_model.py`. **Implemented & Unit Tested.** |
| **Separate M3 Trainer & Dataset** | `M3SequenceBatch`, `M3ReplaySampler`, `M3Trainer` (`m3_dataset.py`, `m3_trainer.py`). | M2 batches lacked frame IDs and `starting_state_id` isolation; avoids breaking M2 baselines. | Modifying `M2Trainer` rejected (`V2` R1); slight code duplication traded for zero M2 regression. | `V2` R1, `test_m3_dataset.py`, `test_m3_trainer.py`. **Implemented & Unit Tested.** |
| **CPU/MPS Numerical Accommodations** | `_accum_dtype` (`float32` MPS) and separable `bin_avg_matrix` pooling (`keys.py`). | MPS lacks `float64` and errors on non-divisible `adaptive_avg_pool2d`. | CPU-only training (`5.78x` slower). | `test_m2_mps_compat.py`, `test_m3_safety.py`. **Implemented & Validated.** |

---

## PART 11 — Remaining Work and Recommended Next Actions

1. **Smallest Next Task (Immediate — Unblocks M3 Verdict):**
   - **Run Full M3 Phase A Benchmark:** Now that R1–R10 remediation is implemented and verified (`fix/m3-remediation`), execute `.venv/bin/python -m acwl.training.m3_experiment --config configs/m3_minigrid_phase_a.yaml` (on `device: mps` with the 3-way `starting_state_id`-disjoint `train`/`val`/`test` split across seeds `[42, 43, 44]`) and populate [M3_PHASE_A_EVALUATION.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_PHASE_A_EVALUATION.md).
2. **Conditional M3 Follow-Up (Only if Phase A Results Justify):**
   - Evaluate whether `k >= 1` rollout re-querying passes gates G1–G4 (`V3_1` §2.2) or whether `Mode 2` cautious backbone unfreezing / `M3 Phase B` `WorkingMemoryBuffer` is needed.
3. **M4 (Reward, Termination, Value Heads & Random-Shooting MPC):**
   - *Files:* `src/acwl/models/{heads,}.py`, `src/acwl/planner/random_shooting.py`, `src/acwl/agents/mpc_agent.py`. *Blocker:* Confirm whether PPO comparison uses a lightweight custom PPO or adds `stable_baselines3` to `pyproject.toml`.
4. **M5–M6 (CEM, Ensemble Uncertainty & Mechanics Discovery):**
   - Add categorical CEM + ensemble disagreement `U_{t+k}` (`M5`), then optional object-centric slots & causal intervention learner (`M6`) after M4 planning works.
5. **M7–M8 (Crafter, Atari & Drone Stretch):**
   - Install and pin `crafter` (+ `gym` if needed) for M7 `64x64x3` transfer; later document ALE/ROMs and extend `ActionSpaceSpec`/`TransitionRecord`/`schemas/transition.schema.json` to continuous float vectors for M8 drone control.

---

## ACWL Current State — One-Page Summary

1. **What exactly have we built?**  
   A clean, strictly tested Python/PyTorch codebase on `main` (`e7f22d2`) implementing **M0** (contracts, toy env, atomic sharded `EpisodeReplayStore`), **M1** (pixel-only `MiniGridPixelAdapter` with pre-reset frame capture), **M2** (`1.12M`-param custom CNN `WorldModel` with EMA target encoder, FiLM predictor, VICReg diagnostics, and controlled counterfactual dataset), and **M3 Phase A code** (spatial-key `EpisodicMemoryStore`, `MemoryRetriever`, `MemoryConditionedBridge`, `MemoryAugmentedWorldModel`, `M3Trainer`, and 7-condition `m3_experiment` runner).
2. **What works today?**  
   All **151/151** tests pass with strict warnings (`pytest -v -W error`) on Apple M5 CPU and MPS: environment adapters, zero-leakage isolation, atomic storage, M2 training/checkpointing, counterfactual collection, M3 memory safety/parity/leakage/trainer/smoke tests, and R1–R10 remediation regression tests.
3. **What has been experimentally demonstrated?**  
   On `MiniGrid-DoorKey-5x5-v0`, M2 action-conditioned prediction is **partially demonstrated**: with balanced counterfactual training (600 MPS steps, 3 seeds), `action_conditioned` beats `action_agnostic` by `-46.4%` on `val_sampler` (`0.007145` vs `0.013325`) and `-46.6%` on dynamic counterfactuals (`3/3` seeds), and beats `action_shuffled` (`+32.7%` error), but suffers from an unconditional `toggle` bias on non-door states and rank compression (`4.33`). **M3 experimental benefit is NOT yet demonstrated** (full 600-step M3 benchmark not yet run).
4. **What is only designed but not implemented?**  
   M3 `Mode 2` fine-tuning, `k >= 1` multi-step memory retrieval, `M3 Phase B` (`WorkingMemoryBuffer`), and **all of M4–M8** (reward/termination/value heads, random-shooting/CEM planners, ensemble uncertainty, object-centric mechanics discovery, Crafter, Atari, and continuous drone control).
5. **What external pretrained models are actually integrated?**  
   **None.** DINOv2, V-JEPA, Qwen3-VL, DreamerV3, TD-MPC2, W&B, Crafter, ALE, and SB3 are neither installed nor imported.
6. **What is the biggest remaining technical challenge?**  
   Twofold: (a) proving M3 episodic memory cures M2's state-unconditional `toggle` bias on held-out MiniGrid states without hurting static accuracy, and (b) overcoming `RandomAgent` exploration sparsity (`0/60` task completions, `65.7%` no-ops) once M4 value/MPC planning is built.
7. **What should be done next?**  
   Merge `fix/m3-remediation` after PR review, run the full 600-step, 3-seed M3 Phase A benchmark (`m3_experiment.py`), inspect the 7-condition results honestly, and only then design & build **M4** (reward/termination/value heads + random-shooting MPC).
8. **What must ChatGPT know before making future architectural decisions?**  
   - **Milestone numbering:** Prompt/early notes sometimes swap M4/M5/M6, but `docs/06_IMPLEMENTATION_PLAN.md` is authoritative (`M4` = reward/value/planner, `M5` = CEM/uncertainty, `M6` = mechanics discovery).  
   - **Strict Apple M5 MPS constraints:** MPS does not support `torch.float64` or non-divisible `F.adaptive_avg_pool2d`; keep `_accum_dtype` and `_adaptive_avg_pool_2d_safe`.  
   - **Discrete-only data contracts:** `ActionSpaceSpec` and `transition.schema.json` reject float actions until M8.  
   - **No foundation-model/LLM assumptions:** Everything currently runs on a `1.12M`-param trainable CNN from scratch.
