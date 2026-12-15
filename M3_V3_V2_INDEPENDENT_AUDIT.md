# ACWL — Independent V2 Audit (`M3_V3_V2_INDEPENDENT_AUDIT.md`)

**Audited Branch:** `research/m3-validation-v2`  
**Audited Commits:** `41e2a3eaab3d2cd3f112855969356d768b4cacb1` (code), `944fb5da0237bb9e5c6b00ad687c0f4334910603` (report)  
**Audited Drive Folder:** [M3_Validation_V2_T4_20261216_41e2a3e](https://drive.google.com/drive/folders/1CVql6q_iV_1f1MwjKE1vMbNKEySmkQMS)

---

## 1. Executive Summary

The V2 benchmark infrastructure (100-state 60/20/20 split, M2 checkpoint provenance, CUDA T4 execution, resume checkpoints, per-starting-state evaluation, and capacity experiments) ran cleanly and without data leakage. However, an independent code and metric audit identified **four critical scientific confounders** that explain V2's paradoxical results and must be resolved in V3 before drawing causal conclusions.

---

## 2. Detailed Audit Findings

### Finding 1 (Critical) — Bridge Constant-Residual Bias Confounds `zeroed_bridge` vs Controls
- **Code References:** `src/acwl/models/memory_bridge.py:135-185`, `src/acwl/models/memory_world_model.py:323-402`.
- **Observation:** In V2, `episodic_surprise_prioritized` (`0.004816`) improved over `zeroed_memory_bridge` (`0.004942`) by `-0.000126`, while `retrieval_shuffled_control` (`0.004819`) and `action_mismatch_retrieval` (`0.004821`) captured **94%–98%** of that improvement.
- **Root Cause:** When `eval_mode == "zeroed_bridge"`, `MemoryConditionedBridge.forward()` short-circuits (`if not bool(retrieved.valid_mask.any().item()): return z_hat_base`). When memory is non-empty (`normal`, `shuffled`, `action_mismatch`), `MemoryConditionedBridge` executes `out_proj(attn_out)` and `mlp(attn_out)` — both containing learned biases (`Linear(..., bias=True)`) and `LayerNorm` — gated by `tanh(alpha_mem) * sigmoid(gate_weight * max_similarity + gate_bias)`. Furthermore, ~65% of MiniGrid transitions are static (`delta = 0`), so permuting across a batch frequently substitutes another zero-delta vector, leaving the bridge's learned bias intact.
- **V3 Requirement:** Add `random_retrieval`, `irrelevant_state_retrieval`, and `memory_content_permutation` alongside `correct_retrieval`, `shuffled_retrieval`, `action_mismatch_retrieval`, `zeroed_memory_bridge`, and `no_memory`, and log per-example retrieved similarity, record identity, gate value, and correction norm.

### Finding 2 (Critical) — `distinct_outcome_top1 = 0.1429` (`1/7`) Reflects Tied No-Op Actions & Static/Dynamic Mixing
- **Code References:** `src/acwl/training/m3_trainer.py:1144-1260`.
- **Observation:** Every `k=4` condition scored exactly `0.1429` (`20/140` probes = `1/7`).
- **Root Cause:** In `MiniGrid-DoorKey-5x5-v0`, at a typical starting state `S`, 4–5 of the 7 actions (`pickup`, `drop`, `toggle`, `done`, and blocked `forward`) produce **identical** no-op observations (`o_{t+1} == o_t`). `evaluate_counterfactual_ranking()` places all 7 actions into `tgt_stack`, so multiple columns of `tgt_stack` are identical. Whenever the predictor outputs a near-static or action-invariant latent, `torch.argmin(dists)` systematically picks a single action index per starting state, yielding **exact `1/7 = 0.1429`**.
- **V3 Requirement:** Never combine static and state-changing transitions into one headline metric. Evaluate **pairwise unique-outcome discrimination** (`obs(S, a_i) != obs(S, a_j)`, chance `0.50`), **deduplicated unique-outcome group ranking** (chance `1 / n_unique_outcomes`), and separate **state-changing** vs **static** action-conditioned prediction loss and per-action accuracy.

### Finding 3 (Major) — Asymmetric Step-3 Admission Gate Explains `2,003` Skipped Surprise Records
- **Code References:** `src/acwl/training/m3_trainer.py:190-195`, `src/acwl/memory/episodic.py:1182-1193`.
- **Observation:** At `capacity=64`, `surprise` skipped `2,003` records while `uniform` skipped `0`.
- **Root Cause:** `populate_episodic_store(..., use_surprise=False)` sets `surprise = 0.0`, which always satisfies `surp_val >= tau_insert` (`0.0 >= 0.0`). In contrast, `SurpriseScorer` outputs standardized z-scores, so ~55% of transitions have `surprise < 0.0` and are rejected at Step 3 (`skipped_low_priority`) before ever reaching capacity eviction (Step 5).
- **V3 Requirement:** Implement full accounting (`proposed`, `inserted`, `merged`, `rejected_duplicate`, `skipped_admission`, `evicted`, `retained`, `unique_states`, `unique_actions`, `unique_outcomes`) and compare **Uniform**, **Surprise-Prioritized**, **Random Admission**, and **Diversity-Aware** policies under capacity pressure.

### Finding 4 (Minor) — Normalization Mismatch in `evaluate_per_starting_state()`
- **Code Reference:** `src/acwl/training/m3_v2_analysis.py:160-170` vs `src/acwl/training/losses.py:199-203`.
- **Observation:** `evaluate_per_starting_state()` normalized features with `F.normalize(..., p=2, dim=-1)` (unit L2 norm, `mean=0.000047`), whereas `compute_world_model_loss()` uses `F.layer_norm(..., (feat_dim,))` (unit per-feature variance, `D=128x` larger squared scale, `mean=0.004942`). While scale-invariant paired t-stats/Cohen's `d_z`/p-values were unaffected, V3 will use `F.layer_norm(..., (feat_dim,))` so per-state loss magnitudes match `compute_world_model_loss()` 1:1.

---

## 3. Reproduction Status & V3 Readiness

All V2 artifacts are preserved unchanged at commit `944fb5d` and Drive folder `1CVql6q_iV_1f1MwjKE1vMbNKEySmkQMS`. The four findings above can be cleanly addressed on `research/m3-validation-v3` without modifying M0/M1/M2 or adding M4+ components.
