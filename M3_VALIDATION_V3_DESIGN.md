# ACWL — M3 Validation V3 Experimental Design

**Branch:** `research/m3-validation-v3` (from `944fb5da0237bb9e5c6b00ad687c0f4334910603`)  
**Prerequisite Audit:** [M3_V3_V2_INDEPENDENT_AUDIT.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_V3_V2_INDEPENDENT_AUDIT.md)

---

## 1. Hypotheses

- **H1 (Retrieval Causality):** Retrieving a relevant episodic experience (`correct_retrieval`) improves action-conditioned held-out prediction more than `random_retrieval`, `shuffled_retrieval`, `action_mismatch_retrieval`, `irrelevant_state_retrieval`, and `memory_content_permutation`.
- **H2 (Action-Outcome Discrimination):** The model distinguishes genuinely distinct counterfactual outcomes (`obs(S, a_i) != obs(S, a_j)`) at the same starting state `S` above chance (`0.50` pairwise; `1 / n_unique_outcomes` deduplicated top-1).
- **H3 (Content vs Pathway Signal):** `correct_retrieval` outperforms `memory_content_permutation` (which preserves **identical** `gate_values`, `max_similarity`, `weights`, and `valid_mask` while permuting `outcome_deltas`), isolating retrieved semantic content from bridge bias.
- **H4 (Surprise Under Capacity Pressure):** Under capacity limits (`64`, `128`), `surprise_prioritized` outperforms `uniform`, `random_admission`, and `diversity_aware` on held-out prediction loss, not merely diversity.

---

## 2. Stage B & Stage D — 8-Condition Retrieval Causality & Bridge Ablation

All 8 conditions share the **exact same** frozen trained M2 backbone (`600` steps on 60 train states), `100`-state `60/20/20` dataset, `EpisodicMemoryStore` (`train`-only), `MemoryConditionedBridge` architecture & initial weights, AdamW optimizer, `600` steps, and `eval_seeds=[42, 43, 44]`:

1. `no_memory`: `retriever=None`, zero bridge correction.
2. `zeroed_memory_bridge`: `eval_mode="zeroed_bridge"`, `retrieved_k0` empty, bridge bypassed (`max_abs_diff == 0.0` vs `no_memory`).
3. `correct_retrieval`: `eval_mode="normal"`, standard `MemoryRetriever.query_step`.
4. `random_retrieval`: `eval_mode="random_retrieval"`, samples `top_m` valid `train` records uniformly at random from `store` with uniform weights (breaks state & action relevance while preserving non-empty `store` tensor distribution).
5. `shuffled_retrieval`: `eval_mode="retrieval_shuffled"`, permutes `RetrievedMemoryBatch` across batch rows.
6. `action_mismatch_retrieval`: `eval_mode="action_mismatch"`, queries with `wrong_actions` (`(a + delta) % num_actions`).
7. `irrelevant_state_retrieval`: `eval_mode="irrelevant_state"`, retrieves valid `train` records from the **lowest-similarity** `state_key`s in `store` (`s_state` minimized instead of maximized, respecting split/causal/sibling isolation).
8. `memory_content_permutation`: `eval_mode="memory_content_permutation"`, preserves **identical** `valid_mask`, `weights`, `max_similarity`, `mean_surprise`, and `retrieved_indices` (hence **identical** gate activation `g`), while permuting `outcome_deltas` across batch rows.

In addition, we run **controlled bridge-trained** runs for `random_retrieval` and `memory_content_permutation` alongside `correct_retrieval` (using `3` seeds) AND evaluate all `8` modes on the trained `correct_retrieval` bridge so both **inference-time causal perturbation** and **training-time matched-compute ablation** are measured!

---

## 3. Stage C — Action-Outcome Understanding Protocol

To eliminate V2's tied-no-op artifact (`1/7 = 0.1429`):
1. **Static vs State-Changing Separation:** Partition test anchor transitions into `state_changing` (`max_abs_diff(o_t, o_{t+1}) > 1e-6`) and `static` (`<= 1e-6`); never combine them into one headline metric.
2. **Pairwise Unique-Outcome Discrimination (`chance = 0.50`):** For each test starting state `S` and each ordered pair `(a_i, a_j)` with `max_abs_diff(o_{t+1}(S, a_i), o_{t+1}(S, a_j)) > 1e-6`, score whether `dist(pred(S, a_i), tgt(S, a_i)) < dist(pred(S, a_i), tgt(S, a_j))` using `F.layer_norm` Huber distance (aligned 1:1 with `compute_world_model_loss`).
3. **Deduplicated Unique-Outcome Ranking (`chance = 1 / n_distinct`):** Cluster identical `o_{t+1}` frames at state `S` into distinct outcome classes; evaluate Top-1 and Top-2 accuracy across distinct outcomes.
4. **Per-Action & Per-State Breakdown:** Report loss and accuracy for each of the 7 MiniGrid actions (`left`, `right`, `forward`, `pickup`, `drop`, `toggle`, `done`) and each of the `20` test starting states.

---

## 4. Stage E — Surprise & Capacity Accounting (`capacity in {64, 128}`)

Compare 4 admission/retention policies on identical `train` transitions & seeds (`42, 43, 44`):
1. `uniform`: `use_surprise=False` (admits all non-merged transitions; evicts lowest priority).
2. `surprise_prioritized`: `SurpriseScorer` + Step-3 `tau_insert=0.0` + priority eviction.
3. `random_admission`: Bernoulli admission (`p=0.45` matching surprise's non-static admission rate) + random/FIFO eviction.
4. `diversity_aware`: Admits/retains maximizing state-key diversity (`diversity_fraction=0.75`, `tau_insert=-1e9` so Step 3 never drops novel states).

Track complete accounting per policy: `proposed`, `inserted`, `merged`, `rejected_duplicate`, `skipped_admission`, `evicted`, `retained`, `unique_starting_states`, `unique_actions`, `unique_outcomes`, plus held-out test loss and retrieval relevance (`mean_top1_sim`).

---

## 5. Stage F — Statistical Methodology

- Independent unit: `starting_state_id` (`N = 20` untouched test states, averaged across `3` training seeds `[42, 43, 44]`).
- Per-state loss uses exact `F.layer_norm` Huber loss matching `compute_world_model_loss()`.
- Report mean, std, 95% Student-t CI, paired Cohen's `d_z`, raw two-sided p-value, and **Holm-Bonferroni adjusted p-value** across the `7` primary paired contrasts (`correct` vs each control).
