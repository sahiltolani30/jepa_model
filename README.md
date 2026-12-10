# Action-Conditioned World Learner (ACWL)

Research prototype for action-conditioned visual world modeling and planning.

## Current Milestone Status

- **M0 — Repository and environment contracts**: Implemented (`AgentObservation`, `PrivilegedDiagnostics`, `EnvStep`, `ActionSpaceSpec`, normalized Gymnasium adapter, `DeterministicToyEnv`, seeding/config/logging utilities, random-action rollout collector, compressed transition storage with episode-boundary checks).
- **M1 — MiniGrid pixel-only adapter**: Implemented (`MiniGridPixelAdapter` using `render_mode="rgb_array"`, runtime `action_space` mapping, optional external `goal` flag, and privileged-state isolation).

> Note: JEPA encoders/predictors, reward/value heads, MPC planners, object slots, LLMs, and drone control are intentionally **not** implemented in M0/M1.

## Setup

```bash
uv sync
```

## Run Tests

```bash
uv run pytest
```
