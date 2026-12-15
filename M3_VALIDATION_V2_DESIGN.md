# ACWL M3 Validation V2 — Research & Experiment Design

**Branch:** `research/m3-validation-v2` (branched from `main` @ `2a633a368778ebd5d34bc8e35852eb5f854fd4c9`)  
**Previous Immutable Phase A Run:** `My Drive/ACWL_Research/M3_Phase_A/M3_Phase_A_600steps_3seeds_T4_20261216_2a633a3` (`1RMtZFdrnn9ynHejGGH_Q4AIowrdOGMMj`)

---

## 1. Audit of Previous Phase A Benchmark (`2a633a3`)

1. **Backbone Provenance (Resolved):** Inspection of `_obtain_frozen_base_model()` (`src/acwl/training/m3_experiment.py:410-475`) and the previous run's Drive artifacts (`03_M2_BACKBONE/training_logs/metrics.jsonl` and `03_M2_BACKBONE/checkpoints/final_model.pt`, SHA-256 `1823f758e8976dc50ecd9d4dbe9edd377432160703b3a952aa338ad660041303`) confirms that the previous benchmark **did** train a genuine M2 `WorldModel` for `600` steps (`loss: 0.273456 -> 0.006852`, `val_loss=0.006453`) before freezing it (`requires_grad=False`, `.eval()`).
2. **Design Weaknesses Identified:**
   - **Small Sample Size:** Only `20` starting states (`12` train, `4` calibration, `4` test), giving only `N = 4` independent test starting states and `28` counterfactual probes.
   - **Zero Eviction Pressure:** Only `94` unique merged records were stored in `capacity=4096`, making `episodic_uniform_no_surprise` vs `episodic_surprise_prioritized` indistinguishable under capacity limits.
   - **Weak Controls Separation:** Shuffled (`0.006609`) and action-mismatch (`0.006626`) controls captured ~75–87% of the gain over zeroed bridge (`0.006726` vs `0.006591`/`0.006600`), and `distinct_outcome_top1` remained at exact `1/7` chance (`0.1429`).
   - **No Per-Starting-State Paired Statistics:** Aggregate mean/std over 3 training seeds masked starting-state variance.
   - **Weights-Only M3 Checkpoints:** `M3Trainer` periodic checkpoints lacked optimizer and RNG/sampler state for exact deterministic resumption.

---

## 2. Research Questions & Hypotheses

- **RQ1 (Retrieval Benefit):** Does correct episodic retrieval outperform `no_memory`, `zeroed_memory_bridge`, `retrieval_shuffled_control`, and `action_mismatch_retrieval` on `>= 20` untouched test starting states?
- **RQ2 (Content Specificity):** Does correct retrieval significantly outperform `retrieval_shuffled_control` and `action_mismatch_retrieval` in paired per-starting-state comparisons (`N >= 20` independent starting states)?
- **RQ3 (Surprise Under Capacity Pressure):** Under real eviction pressure (`capacity in {64, 128, 256}` with `> 300` train transitions), does surprise-prioritized admission/eviction outperform uniform admission/retention?
- **RQ4 (Out-of-Sample Generalization):** Does any memory gain persist across `N >= 20` unseen starting states?
- **RQ5 (Counterfactual Action Discrimination):** Does memory conditioning raise anchor-only `distinct_outcome_top1` above the `1/7` (`0.1429`) chance baseline?

---

## 3. Experimental Design

- **Dataset (`MiniGrid-DoorKey-5x5-v0`):** Target `100` distinct counterfactual starting states (`700` branches across 7 discrete actions) via `discover_minigrid_starting_states` + `collect_minigrid_counterfactual_dataset`:
  - **Train:** `60` starting states (`420` branches) — M2 backbone training, episodic store population, calibration bridge training, and M3 bridge training.
  - **Validation (Calibration):** `20` starting states (`140` branches) — calibration hyperparameter selection only.
  - **Test (Untouched):** `20` starting states (`140` branches, `140` anchor probes) — final evaluation only.
- **M2 Backbone Protocol:** Train M2 `WorldModel` cleanly for `600` steps on the `60`-state V2 train split (avoiding any overlap with the old 20-state split), verify checkpoint loading (`load_m2_backbone` + strict tensor/shape/finiteness/freeze checks), and log `checkpoint_provenance.json`.
- **7 Core Conditions (`600` steps, `eval_seeds=[42, 43, 44]`, `device=cuda`):**
  1. `no_memory`
  2. `zeroed_memory_bridge`
  3. `episodic_uniform_no_surprise` (`capacity=4096` no-pressure baseline)
  4. `episodic_surprise_prioritized` (`capacity=4096` no-pressure baseline)
  5. `retrieval_shuffled_control`
  6. `action_mismatch_retrieval`
  7. `m2_long_context_K16`
- **Controlled Capacity Experiment (`capacity in {64, 128, 256}`):** Compare `episodic_uniform_no_surprise` vs `episodic_surprise_prioritized` on the exact same M2 backbone, train/val/test splits, and `eval_seeds=[42, 43, 44]`, recording insertions, merges, rejections, evictions, occupancy, surprise distribution, and retained `starting_state_id` diversity.
- **Checkpointing & Resumption:** Implement atomic `M3Trainer.save_resume_checkpoint()` / `load_resume_checkpoint()` saving model, optimizer, scheduler, step, Python/NumPy/PyTorch CPU+CUDA RNG, generator bit-state, seed, condition, dataset fingerprint, config hash, and git SHA, verified by an uninterrupted-vs-resumed parity test.
- **Statistical Analysis:** Use `starting_state_id` (`N = 20` independent test states) as the unit of statistical inference (mean, std, 95% CI, paired differences, Cohen's `d_z`, two-sided paired t-test).

---

## 4. Limitations & Non-Goals

- No M4+ components (reward/value heads, MPC, CEM, Crafter, Atari, foundation models, or object slots).
- `MiniGrid-DoorKey-5x5-v0` counterfactuals remain short-horizon (`5x5` grid); if `< 100` unique starting states can be discovered by BFS within `max_steps`, actual discovered count will be reported without fabrication.
