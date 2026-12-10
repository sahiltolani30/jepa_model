# Paste this into your AI coding agent

You are the senior implementation engineer for the Action-Conditioned World Learner (ACWL) research prototype.

First read `README.md` and the relevant documents under `docs/`. The documents are the source of truth for scope, architecture, mathematics, environment contracts, evaluation and acceptance criteria.

## Your first task

Implement **M0 and M1 only** from `docs/06_IMPLEMENTATION_PLAN.md`:

- repository/package scaffold;
- typed observation, step-result and transition interfaces;
- normalized Gymnasium adapter;
- tiny deterministic test environment;
- pixel-only MiniGrid RGB adapter;
- random-action rollout collector;
- transition metadata storage;
- tests for RGB format, action-space mapping, terminal/truncation handling, episode boundaries and privileged-state leakage.

Do not implement JEPA, object slots, relation graphs, memory retrieval, Qwen, CEM or drone control in this first task. Do not create empty placeholder modules for them.

## Mandatory constraints

- Read the Gymnasium environment's actual action and observation spaces at runtime.
- In MiniGrid pixel-only mode, use rendered RGB. Do not pass its symbolic `observation["image"]`, direction integer, object IDs or simulator state to the agent.
- Keep `info` and privileged diagnostics outside the model input type.
- Preserve `terminated` and `truncated` separately.
- Do not sample training sequences across episode boundaries.
- Add tests before claiming completion.
- Pin dependencies only after a compatible environment has been installed and smoke-tested.
- Do not silently change the research specification. Propose a design/document change if a requirement conflicts with the installed environment.

## Required workflow

1. Inspect the repository and current environment.
2. Return a concise implementation plan and proposed files.
3. Implement the smallest complete vertical slice.
4. Run unit and integration tests; show exact commands and outcome summaries.
5. Report changed files, package versions, known limitations and the next milestone.

Never claim that unexecuted tests passed. Never claim that the project has learned mechanics or transferred knowledge at this stage. The first milestone proves only that the environment and data pipeline are correct.
