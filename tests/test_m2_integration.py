"""End-to-end M2 configuration, MiniGrid experiment runner, and integration tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from acwl.config import (
    EnvConfig,
    M2ExperimentConfig,
    M2LossConfig,
    M2ModelConfig,
    M2TrainingConfig,
    load_m2_config,
)
from acwl.training.experiment import main, run_m2_experiment

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_m2_minigrid_config() -> None:
    """Default configs/m2_minigrid.yaml loads with expected provisional M2 fields."""
    cfg = load_m2_config(REPO_ROOT / "configs" / "m2_minigrid.yaml")
    assert isinstance(cfg, M2ExperimentConfig)
    assert cfg.experiment_name == "m2_minigrid_doorkey"
    assert cfg.milestone == "M2"
    assert cfg.seed == 42

    assert cfg.env.backend == "minigrid"
    assert cfg.env.env_id == "MiniGrid-DoorKey-5x5-v0"
    assert cfg.env.include_goal is False
    assert cfg.env.collect_diagnostics is False

    assert cfg.model.channels == (32, 64, 128, 128)
    assert cfg.model.latent_dim == 128
    assert cfg.model.predictor_hidden_dim == 128
    assert cfg.model.action_embed_dim == 64
    assert cfg.model.context_length == 4
    assert cfg.model.include_goal is False
    assert cfg.model.action_agnostic is False
    assert cfg.model.normalize_features is True
    assert cfg.model.target_grid_size is None

    assert cfg.loss.prediction_horizon == 4
    assert cfg.loss.horizon_weights is None
    assert cfg.loss.huber_delta == 1.0
    assert cfg.loss.one_step_weight == 0.5
    assert cfg.loss.lambda_var == 0.05
    assert cfg.loss.lambda_cov == 0.01
    assert cfg.loss.variance_gamma == 1.0

    assert cfg.training.batch_size == 32
    assert cfg.training.learning_rate == pytest.approx(3e-4)
    assert cfg.training.weight_decay == pytest.approx(1e-4)
    assert cfg.training.ema_decay == pytest.approx(0.996)
    assert cfg.training.optimizer == "adamw"
    assert cfg.training.grad_clip_norm == 1.0
    assert cfg.training.num_steps == 100
    assert cfg.training.val_every == 20
    assert cfg.training.checkpoint_every == 50
    assert cfg.training.val_fraction == pytest.approx(0.2)
    assert cfg.training.device == "cpu"
    assert cfg.training.collect_episodes == 16
    assert cfg.training.preprocessing_version == "rgb_float01_v1"


def test_invalid_m2_config_rejection(tmp_path: Path) -> None:
    """Reject booleans, negative/out-of-range values, NaN/Inf, and invalid YAML shapes."""
    with pytest.raises(TypeError, match="latent_dim"):
        M2ModelConfig(latent_dim=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="channels"):
        M2ModelConfig(channels=(32, 64, True, 128))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="channels"):
        M2ModelConfig(channels=(32, 64, 128))
    with pytest.raises(TypeError, match="include_goal"):
        M2ModelConfig(include_goal="false")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="huber_delta"):
        M2LossConfig(huber_delta=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="huber_delta"):
        M2LossConfig(huber_delta=0.0)
    with pytest.raises(ValueError, match="finite"):
        M2LossConfig(huber_delta=float("nan"))
    with pytest.raises(ValueError, match="lambda_var"):
        M2LossConfig(lambda_var=-0.1)
    with pytest.raises(ValueError, match="horizon_weights"):
        M2LossConfig(prediction_horizon=4, horizon_weights=(0.5, 0.5))
    with pytest.raises(ValueError, match="finite"):
        M2LossConfig(prediction_horizon=2, horizon_weights=(0.5, float("inf")))

    with pytest.raises(TypeError, match="seed"):
        M2TrainingConfig(seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="batch_size"):
        M2TrainingConfig(batch_size=0)
    with pytest.raises(ValueError, match="learning_rate"):
        M2TrainingConfig(learning_rate=-1e-3)
    with pytest.raises(ValueError, match="ema_decay"):
        M2TrainingConfig(ema_decay=1.05)
    with pytest.raises(ValueError, match="val_fraction"):
        M2TrainingConfig(val_fraction=0.0)
    with pytest.raises(ValueError, match="val_fraction"):
        M2TrainingConfig(val_fraction=1.0)
    with pytest.raises(ValueError, match="finite"):
        M2TrainingConfig(grad_clip_norm=float("nan"))
    with pytest.raises(ValueError, match="optimizer"):
        M2TrainingConfig(optimizer="sgd")

    bad_yaml = tmp_path / "bad_nan.yaml"
    bad_yaml.write_text(
        (
            "experiment_name: bad\n"
            "milestone: M2\n"
            "env:\n"
            "  backend: minigrid\n"
            "  env_id: MiniGrid-DoorKey-5x5-v0\n"
            "loss:\n"
            "  huber_delta: .nan\n"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite"):
        load_m2_config(bad_yaml)

    mismatch_seed_yaml = tmp_path / "mismatch_seed.yaml"
    mismatch_seed_yaml.write_text(
        (
            "experiment_name: bad\n"
            "milestone: M2\n"
            "seed: 7\n"
            "env:\n"
            "  backend: minigrid\n"
            "  env_id: MiniGrid-DoorKey-5x5-v0\n"
            "training:\n"
            "  seed: 8\n"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="seed"):
        load_m2_config(mismatch_seed_yaml)


def test_m2_minigrid_end_to_end_smoke(tmp_path: Path) -> None:
    """Fast CPU MiniGrid smoke run: collect -> disjoint split -> train -> baselines -> ckpt match."""
    replay_dir = tmp_path / "replay"
    output_dir = tmp_path / "output"
    cfg = M2ExperimentConfig(
        experiment_name="m2_minigrid_smoke",
        milestone="M2",
        env=EnvConfig(
            backend="minigrid",
            env_id="MiniGrid-DoorKey-5x5-v0",
            max_steps=12,
            include_goal=False,
            collect_diagnostics=False,
            action_repeat=1,
        ),
        model=M2ModelConfig(
            channels=(8, 16, 32, 32),
            latent_dim=32,
            predictor_hidden_dim=32,
            action_embed_dim=16,
            context_length=2,
            include_goal=False,
            action_agnostic=False,
            normalize_features=True,
            target_grid_size=None,
        ),
        loss=M2LossConfig(
            prediction_horizon=2,
            horizon_weights=None,
            huber_delta=1.0,
            one_step_weight=0.5,
            lambda_var=0.05,
            lambda_cov=0.01,
            variance_gamma=1.0,
        ),
        training=M2TrainingConfig(
            batch_size=4,
            learning_rate=3e-4,
            weight_decay=1e-4,
            ema_decay=0.996,
            optimizer="adamw",
            grad_clip_norm=1.0,
            num_steps=3,
            val_every=2,
            checkpoint_every=3,
            val_fraction=0.2,
            seed=42,
            device="cpu",
            replay_dir=str(replay_dir),
            output_dir=str(output_dir),
            collect_episodes=5,
            preprocessing_version="rgb_float01_v1",
        ),
    )

    results = run_m2_experiment(cfg)

    assert (replay_dir / "transitions.jsonl").exists()
    split_meta = results["split_metadata"]
    train_keys = {tuple(k) for k in split_meta["train_episode_keys"]}
    val_keys = {tuple(k) for k in split_meta["val_episode_keys"]}
    assert train_keys
    assert val_keys
    assert train_keys.isdisjoint(val_keys)
    assert len(train_keys) + len(val_keys) == 5

    comparisons = results["comparisons"]
    assert set(comparisons.keys()) == {
        "random_init",
        "action_conditioned",
        "action_agnostic",
        "action_shuffled",
    }
    for name, metrics in comparisons.items():
        assert metrics["num_valid_windows"] > 0, f"{name} missing valid windows"
        assert "val_loss" in metrics and metrics["val_loss"] >= 0.0
        assert "val_1step_loss" in metrics and metrics["val_1step_loss"] >= 0.0
        assert "val_loss_h1" in metrics
        assert "val_loss_h2" in metrics
        assert "latent_std_mean" in metrics
        assert "effective_rank" in metrics

    assert results["checkpoint_equivalence"]["max_abs_diff"] == 0.0
    assert Path(results["checkpoint_equivalence"]["checkpoint_path"]).exists()
    assert (output_dir / "action_conditioned" / "metrics.jsonl").exists()
    assert (output_dir / "action_agnostic" / "metrics.jsonl").exists()

    meta_path = output_dir / "run_metadata.json"
    results_path = output_dir / "experiment_results.json"
    assert meta_path.exists()
    assert results_path.exists()

    meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
    assert "git_revision" in meta_json
    assert meta_json["seed_state"]["seed"] == 42
    assert meta_json["config"]["experiment_name"] == "m2_minigrid_smoke"
    assert meta_json["extra"]["split_metadata"]["num_val_episodes"] == len(val_keys)


def test_m2_experiment_cli_reuses_existing_replay(tmp_path: Path) -> None:
    """CLI entrypoint runs cleanly and deterministically reuses existing replay_dir."""
    replay_dir = tmp_path / "cli_replay"
    output_dir = tmp_path / "cli_out"
    cfg_path = tmp_path / "smoke.yaml"
    cfg_path.write_text(
        (
            "experiment_name: m2_cli_smoke\n"
            "milestone: M2\n"
            "seed: 7\n"
            "env:\n"
            "  backend: minigrid\n"
            "  env_id: MiniGrid-DoorKey-5x5-v0\n"
            "  max_steps: 10\n"
            "  include_goal: false\n"
            "  collect_diagnostics: false\n"
            "  action_repeat: 1\n"
            "model:\n"
            "  channels: [8, 16, 32, 32]\n"
            "  latent_dim: 32\n"
            "  predictor_hidden_dim: 32\n"
            "  action_embed_dim: 16\n"
            "  context_length: 2\n"
            "loss:\n"
            "  prediction_horizon: 2\n"
            "training:\n"
            "  batch_size: 4\n"
            "  num_steps: 2\n"
            "  val_every: 2\n"
            "  checkpoint_every: 2\n"
            "  val_fraction: 0.2\n"
            f"  replay_dir: {replay_dir}\n"
            f"  output_dir: {output_dir}\n"
            "  collect_episodes: 5\n"
        ),
        encoding="utf-8",
    )

    rc1 = main(["--config", str(cfg_path)])
    assert rc1 == 0
    first_results = json.loads(
        (output_dir / "experiment_results.json").read_text(encoding="utf-8")
    )

    rc2 = main(["--config", str(cfg_path)])
    assert rc2 == 0
    second_results = json.loads(
        (output_dir / "experiment_results.json").read_text(encoding="utf-8")
    )
    assert first_results["comparisons"] == second_results["comparisons"]
    assert second_results["checkpoint_equivalence"]["max_abs_diff"] == 0.0

    rc3 = main(["--config", str(cfg_path), "--force-recollect"])
    assert rc3 == 0
    third_results = json.loads(
        (output_dir / "experiment_results.json").read_text(encoding="utf-8")
    )
    assert third_results["comparisons"] == first_results["comparisons"]
    assert third_results["checkpoint_equivalence"]["max_abs_diff"] == 0.0
