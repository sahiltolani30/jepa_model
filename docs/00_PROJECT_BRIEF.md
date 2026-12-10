# 00 — Project Brief and Research Contract

## 1. Working title

**Action-Conditioned World Learner (ACWL)**. “Universal” is deliberately avoided in the formal title: generality across arbitrary games and physical systems has not been established.

## 2. Research question

Can an agent learn a useful predictive representation of environment dynamics from visual observations and actions, then use that learned representation to adapt more efficiently to held-out layouts or rule variations than an agent trained from scratch?

## 3. Falsifiable hypotheses

- **H1 — Action-conditioned prediction:** A model conditioned on the actual action sequence predicts future latent observations better than persistence and action-shuffled controls on held-out trajectories.
- **H2 — Mechanic evidence:** In a controlled benchmark with hidden rule variants, the agent can infer action-effect relationships from interventions and predict outcomes on held-out states.
- **H3 — Adaptation benefit:** Pretraining on source tasks improves target-task sample efficiency over an otherwise matched from-scratch model. This must be measured; it is not assumed.
- **H4 — Planning utility:** Planning with the learned model improves task return or success under a fixed interaction budget versus random and model-free baselines, without exploiting obvious model errors.

A failed hypothesis is a valid result. Do not alter evaluation splits after seeing test results.

## 4. MVP scope

### Included

1. Gymnasium-compatible environment interface.
2. Pixel-only visual observation path.
3. Compact trainable CNN visual encoder.
4. Temporal context from a fixed recent-frame window.
5. Action-conditioned latent transition predictor.
6. Multi-step latent rollout loss.
7. Reward and true-termination prediction heads.
8. Value prediction for finite-horizon planning.
9. Replay storage and reproducible sampling.
10. Random-shooting planner first; categorical CEM only after random shooting works.
11. Held-out evaluation and action-shuffle/persistence baselines.

### Explicitly deferred

- Qwen or any LLM inside the per-step control loop.
- End-to-end training of a 1B-parameter model.
- Full object discovery and explicit semantic graph memory.
- Automatic natural-language goal invention.
- Atari and drone support before MiniGrid/Crafter interfaces and metrics are stable.
- Claims of human-like reasoning, general intelligence or general physics understanding.

## 5. Initial benchmark sequence

1. **MiniGrid visual task** — begin with a key/door task and held-out layouts. Render RGB and do not pass MiniGrid's structured `image`, direction integer or simulator state to the model.
2. **Mechanics Lab (controlled extension)** — small configurable visual tasks where object interaction rules can be varied and held out. Use simulator state only as a diagnostic oracle, never as the pixel-only model input.
3. **Crafter** — primary open-world benchmark for exploration, survival and achievements. Use RGB observations and the environment's normal reward signal in reward-conditioned experiments. Report official achievement metrics.
4. **Atari** — later visual/control transfer test; use ALE/Gymnasium-compatible wrappers and document frame skipping/action repeat.
5. **Drone simulation** — final stretch goal, with a separate continuous-action adapter and pixel-only observation track. Ground-truth state is evaluation-only in the vision-only track.

## 6. Success criteria

The MVP is not “complete” because the code runs. It is complete only when:

- the environment/data contracts pass tests;
- the model learns non-trivial action-conditioned prediction on held-out episodes;
- prediction beats persistence and action-shuffled controls on a predeclared metric;
- reward/value predictions are calibrated enough for the planner to be evaluated;
- the planner is compared against random and PPO baselines;
- results are reproducible across multiple seeds;
- no privileged-state leakage is present.

Thresholds should be selected from a pilot run and frozen before the final evaluation. Do not invent arbitrary pass percentages in code.

## 7. Terminology

- **World model:** a learned model of latent state transitions and, where relevant, reward/termination.
- **JEPA-inspired objective:** predict target-encoder representations of future observations rather than reconstructing future pixels. The implementation in this project is an action-conditioned latent dynamics model; do not claim it is a faithful reproduction of Meta's V-JEPA implementation.
- **Mechanic discovery:** infer an action-effect relationship from observed interventions and test it on new states/contexts.
- **Transfer:** measurable improvement on a held-out target condition due to source experience, compared with matched baselines.
- **Privileged data:** simulator internals or labels unavailable to the deployed visual agent.
