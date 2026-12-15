"""Spec-driven M3.4 smoke tests for the multi-seed 7-condition ablation runner."""

from __future__ import annotations

from pathlib import Path

from acwl.config import (
    EnvConfig,
    M2LossConfig,
    M2ModelConfig,
    M2TrainingConfig,
    M3ExperimentConfig,
    M3MemoryConfig,
)
from acwl.memory.episodic import EpisodicMemoryStore
from acwl.training.m3_experiment import run_m3_experiment

SEVEN_CONDITIONS = (
    "no_memory",
    "zeroed_memory_bridge",
    "episodic_uniform_no_surprise",
    "episodic_surprise_prioritized",
    "retrieval_shuffled_control",
    "action_mismatch_retrieval",
    "m2_long_context_K16",
)


def _make_smoke_config(tmp_path: Path, name: str, *, eval_seeds: tuple[int, ...] = (42, 43)) -> M3ExperimentConfig:
    run_dir = tmp_path / name
    return M3ExperimentConfig(
        experiment_name=name,
        milestone="M3",
        env=EnvConfig(
            backend="minigrid",
            env_id="MiniGrid-DoorKey-5x5-v0",
            max_steps=20,
            include_goal=False,
            collect_diagnostics=False,
            action_repeat=1,
        ),
        model=M2ModelConfig(
            channels=(8, 16, 32, 32),
            latent_dim=32,
            predictor_hidden_dim=32,
            action_embed_dim=16,
            context_length=4,
            include_goal=False,
            action_agnostic=False,
            normalize_features=True,
            target_grid_size=4,
        ),
        loss=M2LossConfig(
            prediction_horizon=2,
            huber_delta=1.0,
            one_step_weight=0.5,
            lambda_var=0.0,
            lambda_cov=0.0,
        ),
        training=M2TrainingConfig(
            batch_size=4,
            learning_rate=1e-3,
            weight_decay=1e-4,
            ema_decay=0.996,
            optimizer="adamw",
            grad_clip_norm=1.0,
            num_steps=3,
            val_every=2,
            checkpoint_every=2,
            val_fraction=0.2,
            seed=42,
            device="cpu",
            replay_dir=str(run_dir / "replay"),
            output_dir=str(run_dir / "out"),
            collect_episodes=6,
            preprocessing_version="rgb_float01_v1",
        ),
        memory=M3MemoryConfig(
            capacity=128,
            key_grid_size=2,
            value_grid_size=2,
            num_heads=4,
            init_alpha_mem=0.0,
            freeze_base_model=True,
            retrieval_scope="k0_only",
            allow_online_records=False,
            allow_online_retrieval=False,
            allow_online_hit_updates=False,
            calibrate_on_val=True,
            calibration_key_grid_candidates=(2, 4),
        ),
        eval_seeds=eval_seeds,
    )


def test_m3_experiment_all_seven_conditions_artifacts_and_no_test_leakage(
    tmp_path: Path,
) -> None:
    """run_m3_experiment runs all 7 conditions, saves artifacts, and stores only train records."""
    cfg = _make_smoke_config(tmp_path, "smoke_7cond", eval_seeds=(42, 43))
    summary = run_m3_experiment(cfg)

    assert isinstance(summary, dict)
    conditions = summary.get("conditions", summary)
    for cond in SEVEN_CONDITIONS:
        assert cond in conditions, f"Missing condition {cond}"

    out_dir = Path(cfg.training.output_dir)
    # Per-seed JSONs, checkpoints, calibration metadata, and episodic_store.pt must exist
    json_files = list(out_dir.rglob("*.json"))
    ckpt_files = list(out_dir.rglob("*.pt"))
    assert len(json_files) >= 2
    assert len(ckpt_files) >= 1

    store_paths = list(out_dir.rglob("episodic_store.pt"))
    assert len(store_paths) >= 1
    loaded_store = EpisodicMemoryStore.load(store_paths[0], map_location="cpu")
    assert all(
        loaded_store.get_record(idx).split_tag == "train"
        for idx in range(len(loaded_store))
    )


def test_m3_experiment_determinism_across_identical_seeds(tmp_path: Path) -> None:
    """Two runs with identical config and seed produce identical 7-condition val_loss."""
    cfg_a = _make_smoke_config(tmp_path, "det_a", eval_seeds=(42,))
    cfg_b = _make_smoke_config(tmp_path, "det_b", eval_seeds=(42,))

    res_a = run_m3_experiment(cfg_a)
    res_b = run_m3_experiment(cfg_b)

    cond_a = res_a.get("conditions", res_a)
    cond_b = res_b.get("conditions", res_b)
    for cond in SEVEN_CONDITIONS:
        assert cond_a[cond]["val_loss_mean"] == cond_b[cond]["val_loss_mean"]
