"""End-to-end M2 world-model experiment runner with baseline comparisons."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import torch

from acwl.agents.random_agent import RandomAgent
from acwl.config import M2ExperimentConfig, M2TrainingConfig, load_m2_config
from acwl.contracts.types import ActionSpaceSpec
from acwl.data.collector import RolloutCollector, build_env_adapter
from acwl.data.storage import EpisodeKey, EpisodeReplayStore
from acwl.logging_utils import configure_logging, save_run_metadata
from acwl.models.world_model import WorldModel
from acwl.seeding import seed_everything
from acwl.training.checkpoint import load_checkpoint, save_checkpoint
from acwl.training.dataset import ReplaySequenceSampler
from acwl.training.trainer import M2Trainer, TrainerConfig


def _build_world_model(
    config: M2ExperimentConfig,
    action_spec: ActionSpaceSpec,
    *,
    action_agnostic: bool,
) -> WorldModel:
    """Instantiate a WorldModel matching config and action space spec."""
    return WorldModel.from_action_space_spec(
        action_spec,
        channels=config.model.channels,
        latent_dim=config.model.latent_dim,
        predictor_hidden_dim=config.model.predictor_hidden_dim,
        action_embed_dim=config.model.action_embed_dim,
        max_context_length=max(config.model.context_length, 32),
        target_grid_size=config.model.target_grid_size,
        action_agnostic=action_agnostic,
    )


def _build_optimizer(
    world_model: WorldModel,
    training_cfg: M2TrainingConfig,
) -> torch.optim.Optimizer:
    """Build optimizer strictly over trainable online parameters."""
    params = world_model.online_parameters()
    if training_cfg.optimizer == "adamw":
        return torch.optim.AdamW(
            params,
            lr=training_cfg.learning_rate,
            weight_decay=training_cfg.weight_decay,
        )
    if training_cfg.optimizer == "adam":
        return torch.optim.Adam(
            params,
            lr=training_cfg.learning_rate,
            weight_decay=training_cfg.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {training_cfg.optimizer!r}")


def _build_trainer_config(config: M2ExperimentConfig) -> TrainerConfig:
    """Build TrainerConfig from M2ExperimentConfig sections."""
    return TrainerConfig(
        horizon_weights=config.loss.horizon_weights,
        huber_delta=config.loss.huber_delta,
        normalize_features=config.model.normalize_features,
        one_step_weight=config.loss.one_step_weight,
        variance_gamma=config.loss.variance_gamma,
        lambda_var=config.loss.lambda_var,
        lambda_cov=config.loss.lambda_cov,
        ema_decay=config.training.ema_decay,
        grad_clip_norm=config.training.grad_clip_norm,
        device=config.training.device,
    )


def _verify_checkpoint_equivalence(
    config: M2ExperimentConfig,
    action_spec: ActionSpaceSpec,
    trained_model: WorldModel,
    checkpoint_path: Path,
    val_sampler: ReplaySequenceSampler,
) -> dict[str, float]:
    """Verify exact (max abs diff == 0.0) inference equivalence after checkpoint reload."""
    reloaded_model = _build_world_model(
        config,
        action_spec,
        action_agnostic=config.model.action_agnostic,
    )
    reloaded_model.to(config.training.device)
    load_checkpoint(
        checkpoint_path,
        world_model=reloaded_model,
        map_location=config.training.device,
        restore_rng=False,
    )

    sample_batch = next(
        iter(
            val_sampler.iter_batches(
                min(config.training.batch_size, len(val_sampler)),
                shuffle=False,
            )
        )
    ).to(config.training.device)
    ctx_actions = (
        sample_batch.context_actions
        if sample_batch.context_actions.shape[1] > 0
        else None
    )

    was_training = trained_model.training
    trained_model.eval()
    reloaded_model.eval()
    try:
        with torch.no_grad():
            orig_out = trained_model(
                context_obs_hwc=sample_batch.context_obs,
                rollout_actions=sample_batch.rollout_actions,
                target_obs_hwc=sample_batch.target_obs,
                context_actions=ctx_actions,
                context_mask=sample_batch.context_mask,
                action_mask=sample_batch.valid_mask,
            )
            reloaded_out = reloaded_model(
                context_obs_hwc=sample_batch.context_obs,
                rollout_actions=sample_batch.rollout_actions,
                target_obs_hwc=sample_batch.target_obs,
                context_actions=ctx_actions,
                context_mask=sample_batch.context_mask,
                action_mask=sample_batch.valid_mask,
            )
    finally:
        trained_model.train(was_training)

    diff_z = float((orig_out.z_context - reloaded_out.z_context).abs().max().item())
    diff_pred = float(
        (orig_out.pred_latents - reloaded_out.pred_latents).abs().max().item()
    )
    if orig_out.target_latents is None or reloaded_out.target_latents is None:
        raise RuntimeError("Checkpoint equivalence check requires target_latents")
    diff_target = float(
        (orig_out.target_latents - reloaded_out.target_latents).abs().max().item()
    )
    max_abs_diff = max(diff_z, diff_pred, diff_target)
    if max_abs_diff != 0.0:
        raise RuntimeError(
            f"Checkpoint save/load inference mismatch: max_abs_diff={max_abs_diff}"
        )

    return {
        "max_abs_diff": max_abs_diff,
        "max_abs_diff_z_context": diff_z,
        "max_abs_diff_pred_latents": diff_pred,
        "max_abs_diff_target_latents": diff_target,
    }


def _collect_or_load_replay(
    config: M2ExperimentConfig,
    logger: Any,
    *,
    force_recollect: bool,
) -> tuple[EpisodeReplayStore, ActionSpaceSpec]:
    """Load existing replay store or collect fresh random-agent episodes."""
    replay_dir = Path(config.training.replay_dir)
    adapter = build_env_adapter(config.env)
    try:
        action_spec = adapter.action_space_spec
        if (replay_dir / "transitions.jsonl").exists() and not force_recollect:
            logger.info("Loading existing replay store from %s", replay_dir)
            store = EpisodeReplayStore.load(replay_dir)
        else:
            logger.info(
                "Collecting %d episodes into %s for env %s",
                config.training.collect_episodes,
                replay_dir,
                config.env.env_id,
            )
            store = EpisodeReplayStore(replay_dir)
            agent = RandomAgent(
                action_spec,
                seed=config.training.seed,
                include_goal=config.env.include_goal,
            )
            collector = RolloutCollector(logger=logger)
            collector.collect_episodes(
                adapter,
                agent,
                store,
                num_episodes=config.training.collect_episodes,
                base_seed=config.training.seed,
                run_id=f"{config.experiment_name}_seed{config.training.seed}",
                save=False,
            )
            store.save(mode="overwrite" if force_recollect else "error")
    finally:
        adapter.close()
    return store, action_spec


def _train_and_eval_variant(
    config: M2ExperimentConfig,
    action_spec: ActionSpaceSpec,
    train_sampler: ReplaySequenceSampler,
    val_sampler: ReplaySequenceSampler,
    split_metadata: dict[str, Any],
    *,
    action_agnostic: bool,
    variant_dir: Path,
    eval_before_training: bool,
) -> tuple[WorldModel, torch.optim.Optimizer, M2Trainer, list[dict[str, float]], dict[str, float] | None, dict[str, float]]:
    """Seed, build, optionally pre-evaluate, train, and evaluate one model variant."""
    seed_everything(config.training.seed)
    model = _build_world_model(config, action_spec, action_agnostic=action_agnostic)
    optimizer = _build_optimizer(model, config.training)
    trainer = M2Trainer(
        model,
        optimizer=optimizer,
        config=_build_trainer_config(config),
        output_dir=variant_dir,
    )

    pre_eval: dict[str, float] | None = None
    if eval_before_training:
        pre_eval = trainer.evaluate(
            val_sampler,
            batch_size=config.training.batch_size,
            eval_seed=config.training.seed,
            shuffle_actions=False,
        )

    history = trainer.train(
        train_sampler,
        val_sampler,
        num_steps=config.training.num_steps,
        batch_size=config.training.batch_size,
        val_every=config.training.val_every,
        checkpoint_every=config.training.checkpoint_every,
        seed=config.training.seed,
        config_dict=config.to_dict(),
        split_metadata=split_metadata,
    )
    post_eval = trainer.evaluate(
        val_sampler,
        batch_size=config.training.batch_size,
        eval_seed=config.training.seed,
        shuffle_actions=False,
    )
    return model, optimizer, trainer, history, pre_eval, post_eval


def _close_logger_handlers(logger: logging.Logger) -> None:
    """Flush and close all handlers attached to ``logger`` to avoid leaked file descriptors."""
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


def run_m2_experiment(
    config: M2ExperimentConfig,
    *,
    force_recollect: bool = False,
) -> dict[str, Any]:
    """Execute full M2 experiment: replay collection/loading, training, baselines, and persistence."""
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger_name = f"acwl.{config.experiment_name}"
    _close_logger_handlers(logging.getLogger(logger_name))
    logger = configure_logging(
        name=logger_name,
        log_file=output_dir / "experiment.log",
    )
    try:
        seed_state = seed_everything(config.training.seed)

        store, action_spec = _collect_or_load_replay(
            config, logger, force_recollect=force_recollect
        )
        try:
            train_keys, val_keys = store.train_val_episode_key_split(
                val_fraction=config.training.val_fraction,
                seed=config.training.seed,
                env_id=config.env.env_id,
            )
            if not train_keys or not val_keys:
                raise ValueError(
                    f"Both train and val splits must be non-empty; got train={len(train_keys)}, val={len(val_keys)}"
                )
            overlap: set[EpisodeKey] = set(train_keys) & set(val_keys)
            if overlap:
                raise RuntimeError(f"Train/val EpisodeKey overlap detected: {sorted(overlap)}")

            split_metadata: dict[str, Any] = {
                "env_id": config.env.env_id,
                "val_fraction": config.training.val_fraction,
                "split_seed": config.training.seed,
                "num_train_episodes": len(train_keys),
                "num_val_episodes": len(val_keys),
                "train_episode_keys": [list(k) for k in train_keys],
                "val_episode_keys": [list(k) for k in val_keys],
            }

            train_sampler = ReplaySequenceSampler(
                store,
                context_length=config.model.context_length,
                horizon=config.loss.prediction_horizon,
                episode_keys=train_keys,
            )
            val_sampler = ReplaySequenceSampler(
                store,
                context_length=config.model.context_length,
                horizon=config.loss.prediction_horizon,
                episode_keys=val_keys,
            )

            # 1) & 2) Action-conditioned WorldModel (pre-training random init + trained eval).
            (
                cond_model,
                cond_optimizer,
                cond_trainer,
                cond_history,
                random_init_eval,
                action_conditioned_eval,
            ) = _train_and_eval_variant(
                config,
                action_spec,
                train_sampler,
                val_sampler,
                split_metadata,
                action_agnostic=config.model.action_agnostic,
                variant_dir=output_dir / "action_conditioned",
                eval_before_training=True,
            )
            assert random_init_eval is not None

            # 4) Action-shuffled evaluation control on trained action-conditioned WorldModel.
            action_shuffled_eval = cond_trainer.evaluate(
                val_sampler,
                batch_size=config.training.batch_size,
                eval_seed=config.training.seed,
                shuffle_actions=True,
            )

            # 3) Action-agnostic baseline under matched seed, step budget, and capacity.
            (
                agnostic_model,
                _agnostic_optimizer,
                _agnostic_trainer,
                agnostic_history,
                _unused_pre,
                action_agnostic_eval,
            ) = _train_and_eval_variant(
                config,
                action_spec,
                train_sampler,
                val_sampler,
                split_metadata,
                action_agnostic=True,
                variant_dir=output_dir / "action_agnostic",
                eval_before_training=False,
            )
            cond_param_count = sum(p.numel() for p in cond_model.parameters())
            agnostic_param_count = sum(p.numel() for p in agnostic_model.parameters())
            if cond_param_count != agnostic_param_count:
                raise RuntimeError(
                    f"Capacity mismatch between action-conditioned ({cond_param_count}) "
                    f"and action-agnostic ({agnostic_param_count}) models"
                )

            final_ckpt_path = output_dir / "checkpoints" / "final_model.pt"
            save_checkpoint(
                final_ckpt_path,
                world_model=cond_model,
                optimizer=cond_optimizer,
                step=cond_trainer.step,
                config=config.to_dict(),
                split_metadata=split_metadata,
                overwrite=True,
            )
            ckpt_equiv = _verify_checkpoint_equivalence(
                config,
                action_spec,
                cond_model,
                final_ckpt_path,
                val_sampler,
            )
        finally:
            store.close()

        results: dict[str, Any] = {
            "experiment_name": config.experiment_name,
            "milestone": config.milestone,
            "env_id": config.env.env_id,
            "seed": config.training.seed,
            "action_space_spec": action_spec.to_dict(),
            "split_metadata": split_metadata,
            "model_param_count": cond_param_count,
            "comparisons": {
                "random_init": random_init_eval,
                "action_conditioned": action_conditioned_eval,
                "action_agnostic": action_agnostic_eval,
                "action_shuffled": action_shuffled_eval,
            },
            "checkpoint_equivalence": {
                "checkpoint_path": str(final_ckpt_path),
                **ckpt_equiv,
            },
            "final_train_metrics": {
                "action_conditioned": cond_history[-1] if cond_history else None,
                "action_agnostic": agnostic_history[-1] if agnostic_history else None,
            },
        }

        results_path = output_dir / "experiment_results.json"
        with results_path.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, sort_keys=True)

        save_run_metadata(
            output_dir,
            config,  # type: ignore[arg-type]
            seed_state,
            extra={
                "action_space_spec": action_spec.to_dict(),
                "split_metadata": split_metadata,
                "final_checkpoint": str(final_ckpt_path),
                "checkpoint_equivalence": ckpt_equiv,
                "results_path": str(results_path),
            },
        )

        logger.info(
            "M2 experiment complete | val_loss random=%.4f cond=%.4f agnostic=%.4f shuffled=%.4f | ckpt_max_abs_diff=%.1e",
            random_init_eval["val_loss"],
            action_conditioned_eval["val_loss"],
            action_agnostic_eval["val_loss"],
            action_shuffled_eval["val_loss"],
            ckpt_equiv["max_abs_diff"],
        )
        return results
    finally:
        _close_logger_handlers(logger)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run M2 MiniGrid world-model training and baseline evaluation."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m2_minigrid.yaml"),
        help="Path to M2 YAML experiment configuration.",
    )
    parser.add_argument(
        "--force-recollect",
        action="store_true",
        help="Recollect episodes even if replay_dir already exists.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_m2_config(args.config)
    run_m2_experiment(config, force_recollect=args.force_recollect)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
