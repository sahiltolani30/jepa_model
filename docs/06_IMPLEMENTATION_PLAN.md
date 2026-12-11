# 06 — Implementation Plan and Acceptance Gates

Work milestone by milestone. Do not skip gates because later components depend on verified contracts.

## M0 — Repository and environment contracts

Implement:
- package/project scaffold;
- typed data classes for observations, step results and transitions;
- normalized Gymnasium interface;
- deterministic toy environment for tests;
- configuration loading;
- logging and seeding utilities;
- one random-action rollout collector.

Acceptance:
- reset/step API tests pass;
- terminated and truncated are handled separately;
- RGB is uint8 HWC with declared channel order;
- replay windows never cross episode boundaries;
- privileged data cannot enter policy/model inputs;
- a complete episode can be saved and replayed deterministically where environment supports it.

## M1 — MiniGrid pixel-only adapter

Implement one MiniGrid locked-door/key task using `render_mode="rgb_array"`.

Acceptance:
- the model receives rendered RGB only;
- structured MiniGrid `image`, direction integer and hidden state are not present in `AgentObservation`;
- goal text is separately controlled and documented;
- action count/mapping is read from `action_space`, not assumed globally;
- render, action, reset and episode-boundary tests pass;
- random policy video/trajectory can be recorded.

## M2 — Visual encoder and trajectory dataset

Implement:
- compact CNN producing spatial feature tokens;
- temporal context module over K recent observations;
- EMA target encoder;
- frame preprocessing recorded in config;
- dataset sampler for one-step and multi-step sequences.

Acceptance:
- tensor shapes and dtypes are tested;
- no NaN/Inf at initialization and after a short synthetic training run;
- target encoder receives no gradients;
- EMA update test passes;
- dataset sampler respects termination/truncation boundaries.

## M3 — JEPA-inspired action-conditioned predictor

Implement:
- discrete action embedding;
- one-step latent transition;
- autoregressive multi-step latent rollout using each action in the sequence;
- Huber latent prediction loss;
- online-representation variance/covariance diagnostics and optional regularizer;
- prediction horizon metrics and checkpointing.

Acceptance:
- predictor beats persistence on a deterministic action-sensitive test task;
- correct action input beats action-shuffled input on held-out data;
- one-step and free-running multi-step losses/metrics are logged separately;
- action sequence order test proves that changing action order changes rollout output.

## M4 — Reward/value heads and minimal planner

Implement:
- immediate reward head;
- true-termination head;
- value head with correct n-step or lambda-return target;
- random-shooting planner over short discrete sequences;
- execute-first-action/replan loop.

Acceptance:
- term/truncation unit tests pass;
- reward/value heads beat simple baselines on held-out data;
- planner predictions and actual outcomes are logged;
- planner can be compared against random policy and PPO under matched environment-step budgets.

## M5 — Categorical CEM and uncertainty (optional after M4)

Implement categorical CEM only after random shooting is correct. Add ensemble disagreement only after multiple independently initialized models/heads are available.

Acceptance:
- CEM probability updates remain finite and normalized;
- deterministic tests verify sampling and elite updates;
- uncertainty is calibrated against held-out prediction error;
- planner performance does not rely on obviously high-error imagined states.

## M6 — Mechanics discovery research module

Implement an optional object-centric representation and relation/action-effect learner. Begin with controlled MiniGrid/Mechanics Lab tasks that provide diagnostic object labels.

Acceptance:
- slots are stable enough across adjacent frames to track entities;
- relation metrics on held-out scenes are reported;
- an intervention-based evaluation distinguishes causal effects from correlations;
- privileged labels are not passed to the deployed visual agent;
- a no-object-module ablation is included.

## M7 — Transfer experiments and Crafter

Implement Crafter adapter, old-Gym-to-Gymnasium compatibility wrapper if needed, and benchmark evaluation.

Acceptance:
- only 64x64 RGB frames reach the pixel-only model;
- action space is queried from the environment;
- reward/terminated/truncated mapping is tested;
- no episode windows cross resets;
- official achievement metrics are computed;
- source-pretrained and from-scratch target agents are compared under equal interaction budgets.

## M8 — Atari and drone stretch goals

Add Atari only after documenting wrappers and ROM source. Add drone only with a dedicated continuous action adapter, normalized controls and an RGB-only policy path.

Acceptance:
- wrapper and action semantics are fully documented;
- state/depth/segmentation are diagnostic-only in the pixel track;
- continuous planner has separate tests;
- report cross-domain transfer only if the matched baseline experiment supports it.

## First task to assign to a coding agent

> Note: **M0** and **M1** are complete. For **M2+** tasks, all specification documents (`docs/00_PROJECT_BRIEF.md` through `docs/07_CODING_AGENT_RULES.md`) are now present in `docs/`; the prompt below is preserved as the historical M0/M1 kickoff reference.

“Implement M0 and M1 only. Before coding, read `README.md` and `docs/00_PROJECT_BRIEF.md`, `docs/01_ARCHITECTURE.md`, `docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md`, `docs/06_IMPLEMENTATION_PLAN.md`, and `docs/07_CODING_AGENT_RULES.md`. Return a proposed file tree and dependency plan, then implement the smallest working vertical slice: Gymnasium adapter, deterministic toy test environment, pixel-only MiniGrid adapter, random agent rollout, replay record schema, and tests for leakage/episode boundaries. Do not create placeholder JEPA, memory, graph, Qwen or planning modules. Run the tests and report exact commands/results, changed files, unresolved compatibility questions and next milestone.”
