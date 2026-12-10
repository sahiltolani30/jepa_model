# 07 — Instructions for AI Coding Agents

This file is the operating contract for autonomous coding agents working in this repository.

## 1. Required reading

Before editing code, read the existing authoritative documents:
- `README.md`;
- `docs/00_PROJECT_BRIEF.md`;
- `docs/02_MATHEMATICAL_SPEC.md`;
- `docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md`;
- the current milestone in `docs/06_IMPLEMENTATION_PLAN.md`.

Missing / unprovided source documents (do not invent specifications to fill these gaps):
- `docs/01_ARCHITECTURE.md` (missing/unprovided in this repository; see `README.md` and `docs/06_IMPLEMENTATION_PLAN.md` for current scope);
- `docs/04_*` (missing/unprovided in this repository);
- `docs/05_TRAINING_AND_EVALUATION.md` (missing/unprovided in this repository; see `docs/00_PROJECT_BRIEF.md` Sections 3 and 6 and `docs/06_IMPLEMENTATION_PLAN.md` for currently specified evaluation gates).

## 2. Work in small vertical slices

- Implement only the milestone named in the task.
- Do not scaffold every future module with empty classes or TODO methods.
- Do not change architecture/math silently. Propose a change, explain its consequence, update the relevant document and add tests.
- Prefer the simplest implementation that proves the current milestone.
- Do not introduce an LLM dependency unless explicitly requested by a milestone.

## 3. Correctness requirements

- Use typed interfaces and explicit tensor shapes.
- Add input validation for shapes, dtypes, action ranges and finite values.
- Keep environment state and diagnostics separate from agent observations.
- Preserve `terminated` versus `truncated` semantics.
- Set and log Python, NumPy, PyTorch and environment seeds.
- Ensure replay sampling cannot cross an episode boundary.
- Do not leak future observations into online inference.
- Make device placement explicit and avoid hidden CPU/GPU transfers inside the training loop.
- Save configs, source revision, seed and checkpoint metadata with every experiment.

## 4. Scientific integrity

- Never claim a feature works because a class or function exists.
- Never claim “understanding,” “causal discovery,” “transfer” or “human-like reasoning” without the corresponding held-out evaluation and baselines (note: `docs/05_TRAINING_AND_EVALUATION.md` is missing/unprovided in this repository; follow the falsifiable hypotheses and acceptance criteria in `docs/00_PROJECT_BRIEF.md`, `docs/02_MATHEMATICAL_SPEC.md`, and `docs/06_IMPLEMENTATION_PLAN.md`, and do not invent missing evaluation specs).
- Do not tune on the final test set.
- Do not omit a baseline because it performs better.
- Do not present training loss alone as evidence of performance.
- If an experiment fails, preserve the result and explain it.

## 5. Implementation style

- Keep modules small and single-purpose.
- Use docstrings for public interfaces and comments for non-obvious math/gradient boundaries.
- Prefer deterministic unit tests and small synthetic tasks over slow integration tests for every code path.
- Include at least one integration test for each environment adapter.
- Do not put data collection, neural-network forward logic, planning and logging into one giant class.
- Avoid unnecessary frameworks and dependencies.
- Use a single package manager/lock file. Do not invent version pins without testing compatibility.

## 6. Required response after each task

The coding agent must report:
1. milestone and scope completed;
2. files created/modified;
3. exact test commands and pass/fail output summary;
4. tensor/API shapes or contracts implemented;
5. dependencies and versions changed;
6. known limitations, failures and unresolved questions;
7. whether any document/decision changed;
8. the smallest next task.

Never report tests as passed if they were not executed. Never say an experiment is complete if only a dry-run or shape test was performed.

## 7. Definition of done

A task is done only when:
- implementation exists;
- unit/integration tests for the task pass;
- the public interface is documented;
- no known leakage or episode-boundary bug remains;
- logs/configs are reproducible;
- the agent has provided the report above.

## 8. Prompt template for future tasks

```text
You are implementing the ACWL research prototype. Read README.md and the relevant docs before editing.
Implement ONLY milestone [Mx] from docs/06_IMPLEMENTATION_PLAN.md.
Follow docs/02_MATHEMATICAL_SPEC.md and docs/03_ENVIRONMENT_AND_DATA_CONTRACT.md.
Do not add future modules, hidden rules, privileged state inputs, or unrequested dependencies.
First inspect the existing code and propose a concise implementation plan. Then implement, add tests, run the exact tests, and report changed files, commands/results, limitations and the next smallest task.
If a requirement is ambiguous or conflicts with the current code, stop and explain the conflict rather than silently inventing an interpretation.
```
