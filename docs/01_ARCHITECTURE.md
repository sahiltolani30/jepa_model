# 01 — System Architecture

This document defines the component architecture and data boundaries for **Action-Conditioned World Learner (ACWL)**, grounded in `docs/00_PROJECT_BRIEF.md`, `docs/02_MATHEMATICAL_SPEC.md`, `docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md`, and `docs/06_IMPLEMENTATION_PLAN.md`.

Architectural conventions not yet frozen in `02`, `03`, or `06` are explicitly marked `[PROPOSAL — requires approval before freezing]`.

---

## 1. Architectural Principles

1. **Pixel-only observation boundary:** Deployed agents and world-model forward paths consume only RGB frames (`uint8 [H, W, 3]`, `channel_order="RGB"`) and, when explicitly enabled, an external task `goal` string. Simulator internals (`info`, symbolic grids, object annotations, state vectors, seeds, future frames) are isolated in `PrivilegedDiagnostics` (`docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §2–§3).
2. **Shared predictive world-model core, environment-specific adapters:** Dynamics prediction operates in a common latent spatial-token representation (`[N, D]`), while environment adapters normalize heterogeneous simulator APIs into uniform `AgentObservation`, `ActionSpaceSpec`, `ResetResult`, and `EnvStep` contracts.
3. **Latent-space prediction without pixel reconstruction:** Following `docs/02_MATHEMATICAL_SPEC.md` §4, the world model predicts stop-gradient EMA target representations (`z_target_t`) rather than reconstructing raw future pixels.
4. **Milestone-gated modularity:** Each milestone (`M0`–`M8` in `docs/06_IMPLEMENTATION_PLAN.md`) adds a distinct vertical slice without pre-scaffolding speculative future subsystems (no LLM/Qwen in the step loop, no semantic graph memory in M2–M5, no continuous drone control before M8).

---

## 2. High-Level System Data Flow

```text
Environment (Gymnasium / Legacy Gym + CapturePreResetWrapper)
  │
  ▼  (Environment Adapter: ToyEnvAdapter, MiniGridPixelAdapter, [M7+ Crafter/Atari/Drone])
  ├──► AgentObservation (rgb, env_id, episode_id, step_id, goal=None, proprioception=None)
  │       └─► to_model_input(include_goal) ──► {"rgb": uint8[H,W,3], ("goal": str|None)}
  └──► PrivilegedDiagnostics (state_vector, object_annotations, hidden_rule_id, achievement_ids)
          └─► Evaluation / diagnostics / intervention setup ONLY (never model input)

Rollout & Replay Boundary (M0–M2)
  │
  ▼  RolloutCollector ──► EpisodeReplayStore (transitions.jsonl + packed_zlib/mmap frame shards)
  │                          └─► EpisodeKey = (env_id, run_id, episode_id)
  └──► MaskedWindow / MaskedWindowBatch (right-padded, valid_mask, non-crossing boundaries)

Shared Predictive World-Model Core (M2–M3)
  ├──► Online Frame Encoder      E_phi(o_t)                   -> v_t ∈ R^(N×D)
  ├──► Temporal Context Module   C_psi(v_{t-K+1:t}, a_{...}, e) -> c_t
  ├──► Context Projection Head   P_rho(c_t)                   -> z_t ∈ R^(N×D)
  ├──► Target Encoder (EMA, sg)  sg(E_xi(o_{t+k}))            -> z_target_{t+k} ∈ R^(N×D)
  ├──► Action Encoder            A_eta(a_t, e)                -> u_t
  └──► Latent Transition Model   F_theta(z_hat_{t+k}, u_{t+k}, e) -> z_hat_{t+k+1} ∈ R^(N×D)

Later-Milestone Extensions (M4+)
  ├──► M4: Reward Head R_omega(z_t, u_t), Termination Head T_chi(z_t, u_t),
  │        Value Head V_omega(z_t, g, e) + V_target, Random-Shooting Planner
  ├──► M5: Categorical CEM Planner, Ensemble Disagreement Uncertainty U_{t+k}
  ├──► M6: Object-Centric Slots & Causal Mechanic Discovery Module
  └──► M8: Continuous Action Adapter/Encoder & Continuous MPC Planner (Drone)
```

---

## 3. Environment Boundary & Adapters (`src/acwl/envs/`)

### 3.1 Normalized Gymnasium Boundary (`GymnasiumPixelAdapter`)

Implemented in `acwl.envs.base`:
- **`LegacyGymCompatibilityWrapper`**: Adapts legacy 4-tuple `(obs, reward, done, info)` Gym environments to 5-tuple Gymnasium semantics `(obs, reward, terminated, truncated, info)` using `TimeLimit.truncated`, preserving `terminated` vs. `truncated` distinction (`docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §1).
- **`CapturePreResetWrapper`**: Must wrap the underlying environment *underneath* any same-step autoreset wrapper. Captures `final_rgb` (via `env.render()` or valid RGB `obs`) and optional `final_diagnostics` before an autoreset replaces the terminal state with the next episode's initial state.
- **`GymnasiumPixelAdapter`**: Abstract base adapter enforcing:
  - normalized `reset(seed=..., episode_id=...) -> ResetResult` and `step(action_token) -> EnvStep`;
  - runtime-queried `ActionSpaceSpec` (`adapter.action_space_spec`);
  - explicit `action_repeat >= 1` tracking on `EnvStep` and stored transitions;
  - strict separation between `AgentObservation` and `PrivilegedDiagnostics` (`collect_diagnostics` flag).

### 3.2 Discrete-Action Environments (M0–M2)

1. **`DeterministicToyEnv` / `ToyEnvAdapter`** (`acwl.envs.toy_env`, M0):
   - Fast deterministic grid rendering `uint8 [grid_size * cell_px, grid_size * cell_px, 3]` RGB frames (default `40x40x3` for `grid_size=5, cell_px=8`).
   - `Discrete(4)` `ActionSpaceSpec` (`("up", "right", "down", "left")`).
   - Used for fast unit/integration tests of determinism, `terminated` vs. `truncated`, replay, leakage, and synthetic learnability (`docs/02_MATHEMATICAL_SPEC.md` §10).
2. **`MiniGridPixelAdapter`** (`acwl.envs.minigrid_env`, M1 — **primary M2 visual target**):
   - Instantiates MiniGrid environments (initially `MiniGrid-DoorKey-5x5-v0`) strictly with `render_mode="rgb_array"` (default rendered RGB resolution `160x160x3` `uint8`, or explicit preprocessing recorded via `preprocessing_version` in config).
   - Queries `env.action_space` (`Discrete(N)`) and optional `unwrapped.actions` enum names dynamically via `ActionSpaceSpec.from_gym_space(...)` — never hardcoding an assumed 7-action mapping across environments.
   - Strips MiniGrid's structured `observation["image"]`, `observation["direction"]`, and internal grid state from `AgentObservation`; routes them only to `PrivilegedDiagnostics` when `collect_diagnostics=True`.
   - Passes `observation["mission"]` to `AgentObservation.goal` only when `include_goal=True` is explicitly configured for goal-conditioned experiments.

### 3.3 Deferred Environment Adapters (M7–M8)

- **M7 — Crafter (`CrafterReward-v1`)**: `64x64x3` RGB observations, `17` categorical actions queried at runtime, `LegacyGymCompatibilityWrapper` if required by the installed package, and `PrivilegedDiagnostics.achievement_ids` reserved exclusively for evaluation (`docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §7).
- **M8 — Atari**: ALE/Gymnasium wrapper documenting exact ROM source/licensing, frame skip, action repeat, RGB/grayscale choice, frame stack, and sticky-action configuration (`docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §8).
- **M8 — Drone simulation (stretch goal)**: Dedicated continuous-action adapter with bounded/normalized continuous `ActionSpaceSpec` (see §6.4); in the pixel-only track, `rgb` alone enters `AgentObservation` while simulator `state`, `depth`, and `segmentation` remain in `PrivilegedDiagnostics` (`docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §9).

---

## 4. Observation, Diagnostics, and Replay Data Contracts (`src/acwl/contracts/`, `src/acwl/data/`)

### 4.1 Agent vs. Privileged Isolation

- **`AgentObservation`** (`acwl.contracts.types`): Frozen dataclass containing `rgb` (read-only contiguous `uint8 [H, W, 3]`), `env_id`, `episode_id`, `step_id`, optional `goal: str | None = None`, `proprioception: None` (enforced `None` in the pixel-only benchmark), and `channel_order = "RGB"`. Its `to_model_input(include_goal=...)` method returns strictly `{"rgb": ...}` (or `{"rgb": ..., "goal": ...}` when `include_goal=True`), stripping `env_id`, `episode_id`, `step_id`, and all metadata.
- **`PrivilegedDiagnostics`** (`acwl.contracts.types`): Separate frozen dataclass holding `state_vector`, `object_annotations`, `hidden_rule_id`, and `achievement_ids`. Cannot enter `AgentObservation` or default model forward passes (`assert_no_privileged_leakage` in `acwl.contracts.validation`).

### 4.2 Replay Storage and Windowing (`EpisodeReplayStore`)

- **`RolloutCollector`** (`acwl.data.collector`) records `TransitionRecord` metadata validated against `schemas/transition.schema.json` alongside deduplicated content-addressed RGB frames (`compute_frame_id`).
- **`EpisodeReplayStore`** (`acwl.data.storage`) stores metadata in `transitions.jsonl` and binary RGB frames in sharded `frames/shard_XXXXX.bin` (`storage_format="packed_zlib"` or `"mmap"`).
- Logical episode streams are uniquely keyed by `EpisodeKey = (env_id, run_id, episode_id)` so multi-run or multi-environment stores never collide on `episode_id=0, 1, ...`.
- Contiguous trajectory chains are sorted by `step_id` and split at missing-`step_id` gaps, `terminated=True`, `truncated=True`, and `next_obs_frame_id != obs_frame_id`.
- **`MaskedWindow` / `MaskedWindowBatch`**: Provide right-padded fixed-length trajectory slices (`obs_rgb`, `next_obs_rgb`, `action_tokens`, `action_repeats`, `rewards`, `terminated`, `truncated`, `valid_mask`, `lengths`, `env_id`/`env_ids`, `run_id`/`run_ids`, `episode_id`/`episode_ids`, `step_ids`, `goal`/`goals`/`step_goals`) without ever crossing episode boundaries or gaps.

---

## 5. Shared Predictive World-Model Core (M2–M3)

Per `docs/02_MATHEMATICAL_SPEC.md` §2–§3, the predictive core consists of six functional components operating on pixel-only inputs and normalized actions:

1. **Online Frame Encoder (`E_phi`)**:
   - Maps an individual preprocessed RGB frame `o_t` to spatial feature tokens `v_t = E_phi(o_t) ∈ R^(N×D)` (preserving spatial grid structure `N = H_feat × W_feat` rather than collapsing prematurely to a single vector).
   - `[PROPOSAL — requires approval before freezing]`: Implemented as a compact trainable CNN stem/backbone with explicit feature normalization (Section 4 of `docs/04_MODEL_SELECTION.md`).
2. **Target Frame Encoder (`E_xi`)**:
   - Shares the architecture of `E_phi` without sharing trainable parameters (`docs/02_MATHEMATICAL_SPEC.md` §2).
   - Produces stop-gradient future targets `z_target_t = sg(E_xi(o_t)) ∈ R^(N×D)`.
   - Initialized as `xi <- phi` and updated after each optimizer step exclusively via Exponential Moving Average (EMA):
     $$\xi \leftarrow \tau \xi + (1 - \tau) \phi$$
     where `tau` is configured close to `1` and never updated via gradient descent.
3. **Temporal Context Module (`C_psi`)**:
   - Aggregates the recent context window of `K` frame token grids and aligned prior actions `c_t = C_psi(v_(t-K+1:t), a_(t-K+1:t-1), e)` (`docs/02_MATHEMATICAL_SPEC.md` §2).
   - Must strictly obey causality: only observations `<= t` and actions `< t` may enter `c_t`; right-padded/missing history before episode start (`t < K - 1`) must be masked explicitly without leaking future frames or prior episodes.
4. **Context Projection Head (`P_rho`)**:
   - Maps temporal context `c_t` into the target-token prediction space `z_t = P_rho(c_t) ∈ R^(N×D)` (plus optional pooled/global representation `g_online = mean_n(z_t[n]) ∈ R^D` for variance/covariance diagnostics and regularization).
5. **Action Encoder (`A_eta`)**:
   - Maps native/normalized actions and environment identifier `e` into the shared conditioning latent `u_t = A_eta(a_t, e)`.
   - In **M2–M7**, `A_eta` consumes discrete action tokens `[0, n)` queried from `ActionSpaceSpec` (with optional conditioning on `action_repeat` when action-repeat wrappers are active).
   - In **M8** (drone control), a separate continuous-action encoder replaces the discrete embedding (`docs/02_MATHEMATICAL_SPEC.md` §7).
6. **Action-Conditioned Latent Transition Predictor (`F_theta`)**:
   - Predicts next-step latent spatial tokens `z_hat_(t+1) = F_theta(z_hat_t, u_t, e)` (`docs/02_MATHEMATICAL_SPEC.md` §3).
   - For multi-step rollout horizon `H`, initializes `z_hat_t = z_t` and runs autoregressively:
     $$\hat{z}_{t+k+1} = F_\theta(\hat{z}_{t+k}, A_\eta(a_{t+k}, e), e), \quad k = 0, \dots, H-1$$
     consuming the full action sequence `(a_t, ..., a_{t+H-1})` rather than only the initial action.

`[PROPOSAL — requires approval before freezing]`: To preserve the single-responsibility boundaries in `docs/07_CODING_AGENT_RULES.md` §5, M2/M3 neural components should live in dedicated small modules (e.g., `src/acwl/models/encoder.py`, `src/acwl/models/context.py`, `src/acwl/models/predictor.py`, `src/acwl/models/world_model.py`) rather than inside `envs/` or `data/`.

---

## 6. Deferred & Later-Milestone Subsystems (M4–M8)

The following components are **excluded from M2–M3** and introduced strictly at their target milestones in `docs/06_IMPLEMENTATION_PLAN.md`:

### 6.1 M4 — Reward, Termination, Value Heads & Random-Shooting Planner

- **Reward Head (`R_omega`)**: `r_hat_t = R_omega(z_t, u_t)` predicting immediate scalar reward.
- **Termination Head (`T_chi`)**: `p_term_t = sigmoid(T_chi(z_t, u_t))` predicting *true MDP termination* (`terminated=True`), never `truncated=True`.
- **Value Head (`V_omega`)**: `V_hat_t = V_omega(z_t, g, e)` (omitting `g` for fixed single-goal tasks) paired with a slowly updated target network `V_target` operating in the same latent space (`docs/02_MATHEMATICAL_SPEC.md` §6).
- **Random-Shooting Planner**: Evaluates candidate discrete action sequences `A = (a_t, ..., a_{t+H-1})` by rolling out `F_theta` and scoring `J(A)` with survival weights `m_k = prod_{j<k} (1 - p_term_{t+j})` (`lambda_u = 0` in M4). Executes only `a_t` and replans at `t + 1` (MPC loop).

### 6.2 M5 — Categorical CEM & Epistemic Uncertainty

- **Categorical CEM Planner**: Iterative elite-weighted categorical distribution update over discrete action sequences, implemented only after M4 random shooting is verified (`docs/00_PROJECT_BRIEF.md` §4, `docs/06_IMPLEMENTATION_PLAN.md` M5).
- **Ensemble Disagreement (`U_{t+k}`)**: Independent ensemble of transition heads/models producing calibrated disagreement penalties in `J(A)` (`docs/02_MATHEMATICAL_SPEC.md` §7–§8).

### 6.3 M6 — Mechanics Discovery Module

- Optional object-centric slot/entity representation and causal intervention hypothesis learner representing candidate mechanics as `(subject slot, action, object slot, context, predicted effect, confidence, evidence IDs)` (`docs/02_MATHEMATICAL_SPEC.md` §9).
- Diagnostic object annotations may construct or evaluate controlled intervention experiments, but must never enter the deployed visual agent's observation path.

### 6.4 M8 — Continuous Drone Control & Atari

- **Continuous Action Adapter & Encoder**: Requires extending `ActionSpaceSpec`, `TransitionRecord.action_native`, and `schemas/transition.schema.json` beyond discrete integer actions, normalizing continuous bounds and retaining inverse scaling for logging (`docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md` §9).
- **Continuous MPC Planner**: Gaussian sampling / continuous CEM planner separate from the discrete categorical planner (`docs/02_MATHEMATICAL_SPEC.md` §7).

### 6.5 Explicitly Excluded Scope

Per `docs/00_PROJECT_BRIEF.md` §4, the architecture explicitly excludes:
- Qwen or any LLM inside the per-step control loop;
- End-to-end training of 1B-parameter models;
- Pixel-space reconstruction decoders/losses (unless separately justified by experiment);
- Full semantic graph memory or automatic natural-language goal invention.
