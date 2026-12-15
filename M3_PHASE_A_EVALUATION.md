# ACWL M3 Phase A — Implementation & Evaluation Report

**Branch:** `feat/m3-episodic-memory`  
**Config:** [configs/m3_minigrid_phase_a.yaml](file:///Users/harshitatolani/Sahil/ml/jepa/configs/m3_minigrid_phase_a.yaml)  
**Mode:** Frozen Mode 1 (`freeze_base_model=True`) + `k0_only` retrieval (`retrieval_scope="k0_only"`)

---

## 1. Architecture & Implementation Summary

All M3 Phase A (`M3.1–M3.4`) components have been implemented against [M3_MEMORY_ARCHITECTURE_DESIGN_V3_1.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_MEMORY_ARCHITECTURE_DESIGN_V3_1.md) and [M3_MEMORY_ARCHITECTURE_DESIGN_V3_2.md](file:///Users/harshitatolani/Sahil/ml/jepa/M3_MEMORY_ARCHITECTURE_DESIGN_V3_2.md):

- **M3.1 Episodic Memory Primitives & Config:**
  - [ops.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/memory/ops.py): `safe_masked_softmax`, `accum_dtype`, and input validators.
  - [keys.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/memory/keys.py): `project_spatial_key`, `compute_outcome_delta` (with MPS non-divisible `adaptive_avg_pool2d` bin-averaging fallback).
  - [surprise.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/memory/surprise.py): `SurpriseScorer` / `SurpriseScoreResult`.
  - [episodic.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/memory/episodic.py): `EpisodicMemoryRecord`, `EpisodicMemoryStore` (`add`, `save`, `load`, `clear_online_records`, `fingerprint`, `hit_count_snapshot`).
  - [retriever.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/memory/retriever.py): `MemoryQueryMetadata`, `RetrievedMemoryBatch`, `MemoryRetriever.query_step` (R1–R6 isolation, `k0_only`, `allow_online_*=False` defaults).
  - [config.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/config.py): `M3MemoryConfig`, `M3ExperimentConfig`, `load_m3_config`.
- **M3.2 Bridge & Memory-Augmented World Model:**
  - [memory_bridge.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/memory_bridge.py): `MemoryConditionedBridge` using explicit multi-head cross-attention over `safe_masked_softmax` (no `nn.MultiheadAttention`) and exact `torch.where` zero-bypass parity (`max_abs_diff == 0.0`).
  - [memory_world_model.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/models/memory_world_model.py): `MemoryAugmentedWorldModel`, `MemoryWorldModelOutput`, `load_m2_backbone`, and atomic `save_checkpoint` / `load_checkpoint`.
- **M3.3 Dataset, Trainer & Validation Calibration:**
  - [m3_dataset.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/m3_dataset.py): `M3SequenceBatch` (15-field contract, `to_query_metadata(for_training=False)` stripping `target_frame_ids`) and `M3ReplaySampler` (canonical sorted `EpisodeKey` chains, counterfactual split-contamination check).
  - [m3_trainer.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/m3_trainer.py): `populate_episodic_store`, `calibrate_memory_on_val` (val-only, rebuilding `"train"` store on `key_grid_size`/`tau_outcome_dedup` changes), and `M3Trainer` (Mode-1 parameter immutability + zero-mutation `.evaluate()` across all 4 modes + `both_valid_*` pairing for `action_mismatch`).
- **M3.4 Multi-Seed Ablation Runner:**
  - [m3_experiment.py](file:///Users/harshitatolani/Sahil/ml/jepa/src/acwl/training/m3_experiment.py): `run_m3_experiment` and CLI entrypoint executing all 7 conditions (`no_memory`, `zeroed_memory_bridge`, `episodic_uniform_no_surprise`, `episodic_surprise_prioritized`, `retrieval_shuffled_control`, `action_mismatch_retrieval`, `m2_long_context_K16`) across `eval_seeds`, persisting per-seed JSONs, checkpoints, `memory/episodic_store.pt`, and `calibration_metadata.json`.

---

## 2. Verification & Run Status

> [!NOTE]
> **Verification Scope:** Automated unit, safety, leakage, parity, trainer, and 7-condition end-to-end smoke tests (`tests/test_m3_experiment.py`, 2/2 passed) have been executed and verified. The full 600-step, 60-episode, 3-seed (`eval_seeds: [42, 43, 44]`) MiniGrid benchmark run on [configs/m3_minigrid_phase_a.yaml](file:///Users/harshitatolani/Sahil/ml/jepa/configs/m3_minigrid_phase_a.yaml) has **not** yet been executed in this pass, so no full-scale benchmark numbers are reported or extrapolated below.

To execute the full Phase A benchmark and populate `runs/m3_minigrid_phase_a/experiment_results.json`:

```bash
.venv/bin/python -m acwl.training.m3_experiment --config configs/m3_minigrid_phase_a.yaml
```

---

## 3. 7-Condition Ablation Schema (`mean ± std` over `eval_seeds=[42, 43, 44]`)

| Condition | `val_loss` | `static_toggle_h1` | `distinct_outcome_top1` | `both_valid_val_loss` | `delta_from_zeroed_bridge` | Status |
|---|---|---|---|---|---|---|
| `no_memory` | _Pending full run_ | _Pending full run_ | — | — | _Pending full run_ | Smoke-verified |
| `zeroed_memory_bridge` | _Pending full run_ | _Pending full run_ | — | — | `0.0000` (ref) | Smoke-verified |
| `episodic_uniform_no_surprise` | _Pending full run_ | _Pending full run_ | _Pending full run_ | — | _Pending full run_ | Smoke-verified |
| `episodic_surprise_prioritized` | _Pending full run_ | _Pending full run_ | _Pending full run_ | — | _Pending full run_ | Smoke-verified |
| `retrieval_shuffled_control` | _Pending full run_ | _Pending full run_ | _Pending full run_ | — | _Pending full run_ | Smoke-verified |
| `action_mismatch_retrieval` | _Pending full run_ | _Pending full run_ | _Pending full run_ | _Pending full run_ | _Pending full run_ | Smoke-verified |
| `m2_long_context_K16` | _Pending full run_ | _Pending full run_ | — | — | _Pending full run_ | Smoke-verified |
