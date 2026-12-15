# ACWL M3 Validation V2 — Final Research Report

**Branch:** `research/m3-validation-v2`  
**Verified Commit SHA:** `41e2a3eaab3d2cd3f112855969356d768b4cacb1`  
**Previous Immutable Phase A Run:** `My Drive/ACWL_Research/M3_Phase_A/M3_Phase_A_600steps_3seeds_T4_20261216_2a633a3` (`1RMtZFdrnn9ynHejGGH_Q4AIowrdOGMMj`)  
**V2 Drive Folder:** `My Drive/ACWL_Research/M3_Validation_V2/M3_Validation_V2_T4_20261216_41e2a3e`  
**Hardware:** Google Colab **NVIDIA Tesla T4** (`15,637,086,208` bytes / `15,360 MiB`, Driver `580.82.07`, CUDA `13.0`, PyTorch `2.14.1+cu130`)  
**Total Execution Time:** `3522.9s` (`58m 42.9s`, exit code `0`, `183` artifacts synced & SHA-256 verified)

---

## 1. M2 Backbone Provenance

- **Previous Phase A (`2a633a3`):** Audited `03_M2_BACKBONE/checkpoints/final_model.pt` (SHA-256 `1823f758e8976dc50ecd9d4dbe9edd377432160703b3a952aa338ad660041303`) and `metrics.jsonl` (`600` steps: `0.273456 -> 0.006852`, `val_loss=0.006453`). Confirmed it **was** a genuinely trained & frozen M2 backbone, not random weights.
- **V2 (`41e2a3e`):** Trained a fresh M2 `WorldModel` cleanly for `600` steps on the `60`-state V2 train split (`420` episodes) to prevent any split overlap with the 20-state Phase A run. Validated via `validate_m2_checkpoint()` (`00_MANIFEST/checkpoint_provenance.json`):
  - **SHA-256:** `8d32cb9b5c830794aaf5ea90e70b04afb3c03eee06ebd7ecd543d221a047c06b`
  - **Step:** `600` | **Tensors:** `69` | **Missing/Unexpected Keys:** `[] / []`
  - **Checks:** `all_finite=True`, `exact_param_match=True`, `base_model_frozen=True`, `base_model_eval_mode=True`.

---

## 2. Dataset, Three-Way Split & Calibration

- **Dataset (`MiniGrid-DoorKey-5x5-v0`):** Discovered **`100` distinct starting states** (`700` counterfactual branches across 7 discrete actions).
- **Three-Way `starting_state_id`-Disjoint Split:**
  - **Train:** `60` starting states (`420` episodes, `3,694` windows)
  - **Validation (Calibration):** `20` starting states (`140` episodes, `1,168` windows)
  - **Test (Untouched Final Eval):** `20` starting states (`140` episodes, `1,144` windows)
- **Episodic Store (`train`-only, Seed `42`):** `317` stored records (`317` inserted, `3,377` merged, `0` skipped_low_priority).
- **Validation Calibration (`18` trials, `25` train steps each):** Selected **`key_grid_size=2`**, **`sim_floor=0.0`**, **`tau_outcome_dedup=0.99`** (`best_val_loss=0.00563547`).

---

## 3. Primary 7-Condition Held-Out Test Results (`eval_seeds=[42, 43, 44]`)

*(Note: `m3_experiment.py` emits `val_*` field names; all numbers below were measured on the untouched `test_sampler` of `20` starting states / `140` episodes.)*

| Condition | Test Loss (`mean ± std`) | 1-Step (`h1`) | `static_toggle_h1` (`n=17`) | `distinct_outcome_top1` (`140` probes, `chance=0.1429`) | `delta_from_zeroed_bridge` | Hit Rate | Gate Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_memory` | `0.004942 ± 0.000000` | `0.003179` | `0.000090` | `0.1429` | `+0.000000` | `0.0000` | `0.000000` |
| `zeroed_memory_bridge` | `0.004942 ± 0.000000` | `0.003179` | `0.000090` | `0.1429` | `+0.000000` | `0.0000` | `0.000000` |
| `episodic_uniform_no_surprise` | **`0.004811 ± 0.000002`** | `0.003060` | `0.000090` | `0.1429` | **`-0.000131`** | `1.0000` | `0.022106` |
| `episodic_surprise_prioritized` | `0.004816 ± 0.000001` | `0.003063` | `0.000091` | `0.1429` | `-0.000126` | `1.0000` | `0.020696` |
| `retrieval_shuffled_control` | `0.004819 ± 0.000002` | `0.003067` | `0.000091` | `0.1429` | `-0.000124` | `1.0000` | `0.020696` |
| `action_mismatch_retrieval` | `0.004821 ± 0.000002` | `0.003069` | `0.000091` | `0.1429` | `-0.000122` | `1.0000` | `0.020706` |
| `m2_long_context_K16` | `0.004932 ± 0.000390` | `0.003173` | `0.000096` | `0.1452` | `-0.000010` | — | — |

---

## 4. Per-Starting-State Paired Statistical Analysis (`N = 20` Independent Test States)

Using `starting_state_id` (`N = 20`, averaged over `eval_seeds=[42, 43, 44]` on per-dimension normalized Huber loss):

| Paired Comparison | `N` | Cohen's `d_z` | Two-Sided `p`-value | Interpretation |
|---|---:|---:|---:|---|
| `surprise - zeroed_bridge` | `20` | `-10.23` | `6.59e-21` | Consistent improvement across all 20 states |
| `surprise - shuffled_control` | `20` | `-0.80` | `0.00195` | Statistically significant content effect |
| `surprise - action_mismatch` | `20` | `-1.37` | `6.99e-06` | Statistically significant action-specificity |
| `uniform - zeroed_bridge` | `20` | `-3.08` | `2.48e-11` | Consistent improvement across all 20 states |

*Caveat:* Although `surprise` beats `shuffled` and `action_mismatch` significantly (`p < 0.002`), the controls still capture ~94% of the raw loss delta over `zeroed_bridge` (`-0.000124`/`-0.000122` vs `-0.000126`/`-0.000131`), indicating that most of the bridge's correction magnitude acts as a generic residual bias rather than fine-grained counterfactual outcome selection.

---

## 5. Controlled Capacity Experiment (`capacity in {64, 128, 256}`)

| Capacity | Uniform Test Loss | Uniform Evictions / States Retained | Surprise Test Loss | Surprise Evictions / Skipped / States Retained | `surprise - uniform` |
|---:|---:|---|---:|---|---:|
| `64` | `0.004812 ± 0.000001` | `298` evict / `0` skip / `16` states | `0.004816 ± 0.000001` | `121` evict / `2003` skip / **`33` states** (`surp=1.804`) | `+0.000004` |
| `128` | `0.004813 ± 0.000002` | `200` evict / `0` skip / `34` states | `0.004815 ± 0.000000` | `117` evict / `1184` skip / **`47` states** (`surp=1.122`) | `+0.000003` |
| `256` | `0.004811 ± 0.000002` | `61` evict / `0` skip / `58` states | `0.004816 ± 0.000001` | `48` evict / `159` skip / `57` states (`surp=0.436`) | `+0.000004` |

Surprise prioritization **doubles starting-state diversity** at tight capacity (`33` vs `16` states at `capacity=64`), but does **not** improve held-out prediction loss over uniform retention (`+0.000003` to `+0.000004`).

---

## 6. Research Verdict (Part 13 Criteria)

- **RQ1 (Improves over no/zeroed/shuffled/mismatch?):** **Yes** on held-out loss (`0.004811`/`0.004816` vs `0.004942`, `0.004819`, `0.004821`).
- **RQ2 (Content-specific?):** **Weakly/Partially** — statistically significant vs controls (`p=0.00195`, `p=6.99e-6`), yet controls capture ~94% of the gain over zeroed bridge.
- **RQ3 (Surprise helps under capacity pressure?):** **No** for prediction loss; **Yes** for state diversity at `capacity=64, 128`.
- **RQ4 (Generalizes to 20 unseen states?):** **Yes** for overall loss (`d_z=-10.23`), **No** for counterfactual ranking.
- **RQ5 (Counterfactual top-1 ranking above chance?):** **No** (`0.1429` = exact `1/7` chance across `140` probes).

**Final Recommendation: M3 IS PARTIALLY VALIDATED.** Episodic retrieval provides a reproducible, statistically significant held-out prediction improvement over zeroed/shuffled/mismatch controls on `N=20` unseen starting states with a verified trained M2 backbone, but fails to separate counterfactual action outcomes above `1/7` chance (`0.1429`) and shows no loss advantage for surprise prioritization under capacity pressure.
