"""End-to-end M3 Phase A multi-seed ablation runner and artifact persistence."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import logging
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from acwl.agents.random_agent import RandomAgent
from acwl.config import M3ExperimentConfig, load_m3_config
from acwl.contracts.types import ActionSpaceSpec
from acwl.data.collector import RolloutCollector, build_env_adapter
from acwl.data.storage import EpisodeKey, EpisodeReplayStore
from acwl.logging_utils import configure_logging, save_run_metadata
from acwl.memory.episodic import EpisodicMemoryStore
from acwl.memory.ops import canonical_device
from acwl.memory.retriever import MemoryRetriever
from acwl.memory.surprise import SurpriseScorer
from acwl.models.memory_bridge import MemoryConditionedBridge
from acwl.models.memory_world_model import MemoryAugmentedWorldModel, load_m2_backbone
from acwl.models.world_model import WorldModel
from acwl.seeding import seed_everything
from acwl.training.checkpoint import save_checkpoint
from acwl.training.dataset import ReplaySequenceSampler
from acwl.training.m3_dataset import M3ReplaySampler
from acwl.training.m3_trainer import (
    M3Trainer,
    calibrate_memory_on_val,
    populate_episodic_store,
)
from acwl.training.trainer import M2Trainer, TrainerConfig

M3_ABLATION_CONDITIONS: tuple[str, ...] = (
    "no_memory",
    "zeroed_memory_bridge",
    "episodic_uniform_no_surprise",
    "episodic_surprise_prioritized",
    "retrieval_shuffled_control",
    "action_mismatch_retrieval",
    "m2_long_context_K16",
)


def _close_logger_handlers(logger: logging.Logger) -> None:
    """Flush and close all handlers attached to ``logger``."""
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


def _build_base_world_model(
    config: M3ExperimentConfig,
    action_spec: ActionSpaceSpec,
    *,
    max_context_length: int | None = None,
) -> WorldModel:
    """Instantiate an M2 ``WorldModel`` matching ``config`` and ``action_spec``."""
    ctx_cap = (
        max(int(max_context_length), 32)
        if max_context_length is not None
        else max(config.model.context_length, 32)
    )
    return WorldModel.from_action_space_spec(
        action_spec,
        channels=config.model.channels,
        latent_dim=config.model.latent_dim,
        predictor_hidden_dim=config.model.predictor_hidden_dim,
        action_embed_dim=config.model.action_embed_dim,
        max_context_length=ctx_cap,
        target_grid_size=config.model.target_grid_size,
        action_agnostic=config.model.action_agnostic,
    )


def _build_bridge(config: M3ExperimentConfig) -> MemoryConditionedBridge:
    """Instantiate a ``MemoryConditionedBridge`` from ``config.memory``."""
    return MemoryConditionedBridge(
        latent_dim=config.model.latent_dim,
        num_heads=config.memory.num_heads,
        num_mem_tokens=config.memory.value_grid_size ** 2,
        mlp_hidden_dim=config.memory.mlp_hidden_dim,
        init_alpha_mem=config.memory.init_alpha_mem,
    )


def _build_optimizer(
    params: list[torch.nn.Parameter],
    training_cfg: Any,
) -> torch.optim.Optimizer:
    """Build AdamW/Adam optimizer over ``params``."""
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


def _build_trainer_config(config: M3ExperimentConfig) -> TrainerConfig:
    """Build ``TrainerConfig`` from ``M3ExperimentConfig``."""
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


def _prepare_replay_and_splits(
    config: M3ExperimentConfig,
    logger: logging.Logger,
    *,
    force_recollect: bool,
    counterfactual_num_states: int | None = None,
) -> tuple[
    EpisodeReplayStore,
    ActionSpaceSpec,
    tuple[EpisodeKey, ...],
    tuple[EpisodeKey, ...],
    Path | None,
]:
    """Load or collect replay data and build disjoint train/val ``EpisodeKey`` splits."""
    replay_dir = Path(config.training.replay_dir)
    cf_index_path: Path | None = (
        Path(config.counterfactual_index_path)
        if config.counterfactual_index_path is not None
        else None
    )

    adapter = build_env_adapter(config.env)
    try:
        action_spec = adapter.action_space_spec
        if cf_index_path is not None:
            if not cf_index_path.exists():
                raise FileNotFoundError(
                    f"counterfactual_index_path not found: {cf_index_path}"
                )
            cf_payload = json.loads(cf_index_path.read_text(encoding="utf-8"))
            cf_replay_dir = cf_index_path.parent / "replay"
            target_replay = cf_replay_dir if (cf_replay_dir / "transitions.jsonl").exists() else replay_dir
            store = EpisodeReplayStore.load(target_replay)
            train_keys = tuple(tuple(k) for k in cf_payload["train_episode_keys"])  # type: ignore[misc]
            val_keys = tuple(tuple(k) for k in cf_payload["val_episode_keys"])  # type: ignore[misc]
            return store, action_spec, train_keys, val_keys, cf_index_path

        if (replay_dir / "transitions.jsonl").exists() and not force_recollect:
            logger.info("Loading existing replay store from %s", replay_dir)
            store = EpisodeReplayStore.load(replay_dir)
        elif config.env.backend == "minigrid" and (
            counterfactual_num_states is None or counterfactual_num_states > 0
        ):
            from acwl.data.counterfactual import collect_minigrid_counterfactual_dataset
            num_states = (
                counterfactual_num_states
                if counterfactual_num_states is not None
                else max(4, min(20, config.training.collect_episodes // 3 or 4))
            )
            cf_out_dir = Path(config.training.output_dir) / "counterfactual_data"
            logger.info(
                "Collecting MiniGrid counterfactual dataset (%d starting states) into %s",
                num_states,
                cf_out_dir,
            )
            cf_res = collect_minigrid_counterfactual_dataset(
                cf_out_dir,
                env_id=config.env.env_id,
                num_states=num_states,
                val_fraction=config.training.val_fraction,
                seed=config.training.seed,
                max_steps=config.env.max_steps,
                context_length=config.model.context_length,
                horizon=config.loss.prediction_horizon,
            )
            store = EpisodeReplayStore.load(cf_res.replay_dir)
            return (
                store,
                action_spec,
                tuple(cf_res.train_episode_keys),
                tuple(cf_res.val_episode_keys),
                cf_res.index_path,
            )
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

    train_keys, val_keys = store.train_val_episode_key_split(
        val_fraction=config.training.val_fraction,
        seed=config.training.seed,
        env_id=config.env.env_id,
    )
    if not train_keys or not val_keys:
        raise ValueError(
            f"Both train and val splits must be non-empty; got train={len(train_keys)}, val={len(val_keys)}"
        )
    overlap = set(train_keys) & set(val_keys)
    if overlap:
        raise RuntimeError(f"Train/val EpisodeKey overlap detected: {sorted(overlap)}")
    return store, action_spec, train_keys, val_keys, cf_index_path


def _obtain_frozen_base_model(
    config: M3ExperimentConfig,
    action_spec: ActionSpaceSpec,
    store: EpisodeReplayStore,
    train_keys: tuple[EpisodeKey, ...],
    val_keys: tuple[EpisodeKey, ...],
    output_dir: Path,
) -> WorldModel:
    """Load frozen M2 backbone from ``config.m2_checkpoint_path`` or train one."""
    dev = canonical_device(config.training.device)
    base_model = _build_base_world_model(config, action_spec)
    base_model.to(dev)

    if config.m2_checkpoint_path is not None:
        dummy_bridge = _build_bridge(config).to(dev)
        tmp_m3 = MemoryAugmentedWorldModel(
            base_model=base_model,
            bridge=dummy_bridge,
            retriever=None,
            key_grid_size=config.memory.key_grid_size,  # type: ignore[arg-type]
            value_grid_size=config.memory.value_grid_size,
            freeze_base_model=True,
            retrieval_scope="k0_only",
        )
        load_m2_backbone(config.m2_checkpoint_path, tmp_m3, map_location=dev)
        base_model.zero_grad(set_to_none=True)
        base_model.requires_grad_(False)
        base_model.eval()
        return base_model

    train_sampler_m2 = ReplaySequenceSampler(
        store,
        context_length=config.model.context_length,
        horizon=config.loss.prediction_horizon,
        episode_keys=train_keys,
    )
    val_sampler_m2 = ReplaySequenceSampler(
        store,
        context_length=config.model.context_length,
        horizon=config.loss.prediction_horizon,
        episode_keys=val_keys,
    )
    opt = _build_optimizer(base_model.online_parameters(), config.training)
    trainer = M2Trainer(
        base_model,
        optimizer=opt,
        config=_build_trainer_config(config),
        output_dir=output_dir / "backbone_m2",
    )
    trainer.train(
        train_sampler_m2,
        val_sampler_m2,
        num_steps=config.training.num_steps,
        batch_size=config.training.batch_size,
        val_every=config.training.val_every,
        checkpoint_every=config.training.checkpoint_every,
        seed=config.training.seed,
        config_dict=config.to_dict(),
        split_metadata={
            "train_episode_keys": [list(k) for k in train_keys],
            "val_episode_keys": [list(k) for k in val_keys],
        },
    )
    save_checkpoint(
        output_dir / "backbone_m2" / "final_model.pt",
        world_model=base_model,
        optimizer=opt,
        step=trainer.step,
        config=config.to_dict(),
        split_metadata={"env_id": config.env.env_id},
        overwrite=True,
    )
    base_model.zero_grad(set_to_none=True)
    base_model.requires_grad_(False)
    base_model.eval()
    return base_model


def _make_store(
    config: M3ExperimentConfig,
    action_spec: ActionSpaceSpec,
    *,
    key_grid_size: Literal[2, 4],
    tau_outcome_dedup: float,
    device: torch.device,
) -> EpisodicMemoryStore:
    return EpisodicMemoryStore(
        capacity=config.memory.capacity,
        latent_dim=config.model.latent_dim,
        key_grid_size=key_grid_size,
        value_grid_size=config.memory.value_grid_size,
        num_actions=action_spec.n,
        allowed_splits=("train",),
        tau_dedup=config.memory.tau_dedup,
        tau_outcome_dedup=tau_outcome_dedup,
        tau_insert=config.memory.tau_insert,
        diversity_fraction=config.memory.diversity_fraction,
        eviction_weights=config.memory.eviction_weights,
        allow_online_records=False,
        seed=config.training.seed,
        device=device,
    )


def _make_retriever(
    config: M3ExperimentConfig,
    store: EpisodicMemoryStore,
    *,
    sim_floor: float,
) -> MemoryRetriever:
    return MemoryRetriever(
        store,
        top_m=config.memory.top_m,
        sim_floor=sim_floor,
        temperature=config.memory.temperature,
        w_state=config.memory.w_state,
        w_act=config.memory.w_act,
        w_surp=config.memory.w_surp,
        w_rec=config.memory.w_rec,
        lambda_exact=config.memory.lambda_exact,
        require_exact_action=config.memory.require_exact_action,
        retrieval_scope="k0_only",
        allow_online_retrieval=False,
        allow_online_hit_updates=False,
    )


def _aggregate_condition_stats(
    per_seed_results: list[dict[str, dict[str, float]]],
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute ``mean`` and ``std`` across seeds for each condition and metric."""
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for cond in M3_ABLATION_CONDITIONS:
        metric_names = sorted(per_seed_results[0][cond].keys())
        cond_stats: dict[str, dict[str, float]] = {}
        for m_name in metric_names:
            vals = [float(seed_res[cond][m_name]) for seed_res in per_seed_results]
            arr = np.asarray(vals, dtype=np.float64)
            cond_stats[m_name] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=0)),
            }
        summary[cond] = cond_stats
    return summary


def run_m3_experiment(
    config: M3ExperimentConfig,
    *,
    force_recollect: bool = False,
    counterfactual_num_states: int | None = None,
) -> dict[str, Any]:
    """Execute the full M3 Phase A 7-condition multi-seed ablation experiment."""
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
        dev = canonical_device(config.training.device)

        store, action_spec, train_keys, val_keys, cf_index_path = (
            _prepare_replay_and_splits(
                config,
                logger,
                force_recollect=force_recollect,
                counterfactual_num_states=counterfactual_num_states,
            )
        )
        try:
            train_sampler = M3ReplaySampler(
                store,
                context_length=config.model.context_length,
                horizon=config.loss.prediction_horizon,
                split_tag="train",
                episode_keys=train_keys,
                counterfactual_index_path=cf_index_path,
            )
            val_sampler = M3ReplaySampler(
                store,
                context_length=config.model.context_length,
                horizon=config.loss.prediction_horizon,
                split_tag="val",
                episode_keys=val_keys,
                counterfactual_index_path=cf_index_path,
            )

            # Same anchor windows (episode_keys, anchor_steps) with context_length=16.
            train_sampler_k16 = ReplaySequenceSampler(
                store,
                context_length=16,
                horizon=config.loss.prediction_horizon,
                episode_keys=train_keys,
            )
            val_sampler_k16 = ReplaySequenceSampler(
                store,
                context_length=16,
                horizon=config.loss.prediction_horizon,
                episode_keys=val_keys,
            )

            base_model = _obtain_frozen_base_model(
                config, action_spec, store, train_keys, val_keys, output_dir
            )

            # Validation-only calibration (strictly never touches test split).
            selected_gk: Literal[2, 4] = config.memory.key_grid_size  # type: ignore[assignment]
            selected_sim_floor: float = config.memory.sim_floor
            selected_tau_out: float = config.memory.tau_outcome_dedup
            calibration_payload: dict[str, Any] = {
                "calibrated": False,
                "key_grid_size": int(selected_gk),
                "sim_floor": float(selected_sim_floor),
                "tau_outcome_dedup": float(selected_tau_out),
            }
            if config.memory.calibrate_on_val:
                sim_cands = tuple(
                    sorted({float(config.memory.sim_floor), 0.5, 0.8})
                )
                cal_bridge = _build_bridge(config).to(dev)
                cal_res = calibrate_memory_on_val(
                    base_model,
                    cal_bridge,
                    train_sampler,
                    val_sampler,
                    key_grid_sizes=config.memory.calibration_key_grid_candidates,  # type: ignore[arg-type]
                    sim_floors=sim_cands,
                    tau_outcome_dedups=(config.memory.tau_outcome_dedup,),
                    capacity=config.memory.capacity,
                    value_grid_size=config.memory.value_grid_size,
                    top_m=config.memory.top_m,
                    temperature=config.memory.temperature,
                    tau_dedup=config.memory.tau_dedup,
                    tau_insert=config.memory.tau_insert,
                    use_surprise=True,
                    batch_size=config.training.batch_size,
                    huber_delta=config.loss.huber_delta,
                    normalize_features=config.model.normalize_features,
                    device=dev,
                )
                selected_gk = cal_res.best_key_grid_size
                selected_sim_floor = cal_res.best_sim_floor
                selected_tau_out = cal_res.best_tau_outcome_dedup
                calibration_payload = {
                    "calibrated": True,
                    "key_grid_size": int(selected_gk),
                    "sim_floor": float(selected_sim_floor),
                    "tau_outcome_dedup": float(selected_tau_out),
                    "best_val_loss": float(cal_res.best_val_loss),
                    "trials": list(cal_res.trials),
                }
            cal_path = output_dir / "calibration_metadata.json"
            cal_path.write_text(
                json.dumps(calibration_payload, indent=2, sort_keys=True),
                encoding="utf-8",
            )

            per_seed_results: list[dict[str, dict[str, float]]] = []
            for eval_seed in config.eval_seeds:
                seed_everything(eval_seed)
                seed_dir = output_dir / f"seed_{eval_seed}"
                seed_dir.mkdir(parents=True, exist_ok=True)

                # Populate train-only episodic stores (surprise vs uniform).
                scorer = SurpriseScorer(
                    huber_delta=config.memory.surprise_huber_delta,
                    ema_decay=config.memory.surprise_ema_decay,
                    clip_z=config.memory.surprise_clip_z,
                    eps=config.memory.surprise_eps,
                )
                store_surprise = _make_store(
                    config,
                    action_spec,
                    key_grid_size=selected_gk,
                    tau_outcome_dedup=selected_tau_out,
                    device=dev,
                )
                pop_surp = populate_episodic_store(
                    base_model,
                    train_sampler,
                    store_surprise,
                    use_surprise=True,
                    surprise_scorer=scorer,
                    batch_size=config.training.batch_size,
                    device=dev,
                )
                store_path = seed_dir / "memory" / "episodic_store.pt"
                store_surprise.save(store_path, overwrite=True)

                store_uniform = _make_store(
                    config,
                    action_spec,
                    key_grid_size=selected_gk,
                    tau_outcome_dedup=selected_tau_out,
                    device=dev,
                )
                pop_unif = populate_episodic_store(
                    base_model,
                    train_sampler,
                    store_uniform,
                    use_surprise=False,
                    batch_size=config.training.batch_size,
                    device=dev,
                )

                # 1) no_memory (exact M2 parity)
                no_mem_bridge = _build_bridge(config).to(dev)
                no_mem_model = MemoryAugmentedWorldModel(
                    base_model=base_model,
                    bridge=no_mem_bridge,
                    retriever=None,
                    key_grid_size=selected_gk,
                    value_grid_size=config.memory.value_grid_size,
                    freeze_base_model=True,
                    retrieval_scope="k0_only",
                )
                no_mem_trainer = M3Trainer(
                    no_mem_model,
                    optimizer=_build_optimizer(
                        no_mem_model.online_parameters(), config.training
                    ),
                    config=_build_trainer_config(config),
                    device=dev,
                )
                no_mem_eval = no_mem_trainer.evaluate(
                    val_sampler,
                    batch_size=config.training.batch_size,
                    eval_seed=eval_seed,
                    mode="normal",
                )

                # 2) episodic_uniform_no_surprise
                seed_everything(eval_seed)
                ret_uniform = _make_retriever(
                    config, store_uniform, sim_floor=selected_sim_floor
                )
                bridge_unif = _build_bridge(config).to(dev)
                model_unif = MemoryAugmentedWorldModel(
                    base_model=base_model,
                    bridge=bridge_unif,
                    retriever=ret_uniform,
                    key_grid_size=selected_gk,
                    value_grid_size=config.memory.value_grid_size,
                    freeze_base_model=True,
                    retrieval_scope="k0_only",
                )
                trainer_unif = M3Trainer(
                    model_unif,
                    optimizer=_build_optimizer(
                        model_unif.online_parameters(), config.training
                    ),
                    config=_build_trainer_config(config),
                    device=dev,
                    output_dir=seed_dir / "episodic_uniform_no_surprise",
                )
                trainer_unif.train(
                    train_sampler,
                    val_sampler,
                    num_steps=config.training.num_steps,
                    batch_size=config.training.batch_size,
                    val_every=config.training.val_every,
                    checkpoint_every=config.training.checkpoint_every,
                    seed=eval_seed,
                    config_dict=config.to_dict(),
                )
                model_unif.save_checkpoint(
                    seed_dir / "episodic_uniform_no_surprise" / "checkpoints" / "final_model.pt",
                    step=trainer_unif.step,
                    config=config.to_dict(),
                    overwrite=True,
                )
                eval_unif = trainer_unif.evaluate(
                    val_sampler,
                    batch_size=config.training.batch_size,
                    eval_seed=eval_seed,
                    mode="normal",
                )

                # 3) episodic_surprise_prioritized + controls (zeroed, shuffled, action_mismatch)
                seed_everything(eval_seed)
                ret_surp = _make_retriever(
                    config, store_surprise, sim_floor=selected_sim_floor
                )
                bridge_surp = _build_bridge(config).to(dev)
                model_surp = MemoryAugmentedWorldModel(
                    base_model=base_model,
                    bridge=bridge_surp,
                    retriever=ret_surp,
                    key_grid_size=selected_gk,
                    value_grid_size=config.memory.value_grid_size,
                    freeze_base_model=True,
                    retrieval_scope="k0_only",
                )
                trainer_surp = M3Trainer(
                    model_surp,
                    optimizer=_build_optimizer(
                        model_surp.online_parameters(), config.training
                    ),
                    config=_build_trainer_config(config),
                    device=dev,
                    output_dir=seed_dir / "episodic_surprise_prioritized",
                )
                trainer_surp.train(
                    train_sampler,
                    val_sampler,
                    num_steps=config.training.num_steps,
                    batch_size=config.training.batch_size,
                    val_every=config.training.val_every,
                    checkpoint_every=config.training.checkpoint_every,
                    seed=eval_seed,
                    config_dict=config.to_dict(),
                )
                model_surp.save_checkpoint(
                    seed_dir / "episodic_surprise_prioritized" / "checkpoints" / "final_model.pt",
                    step=trainer_surp.step,
                    config=config.to_dict(),
                    overwrite=True,
                )
                eval_surp = trainer_surp.evaluate(
                    val_sampler,
                    batch_size=config.training.batch_size,
                    eval_seed=eval_seed,
                    mode="normal",
                )
                eval_zeroed = trainer_surp.evaluate(
                    val_sampler,
                    batch_size=config.training.batch_size,
                    eval_seed=eval_seed,
                    mode="zeroed_bridge",
                )
                eval_shuffled = trainer_surp.evaluate(
                    val_sampler,
                    batch_size=config.training.batch_size,
                    eval_seed=eval_seed,
                    mode="retrieval_shuffled",
                )
                eval_mismatch = trainer_surp.evaluate(
                    val_sampler,
                    batch_size=config.training.batch_size,
                    eval_seed=eval_seed,
                    mode="action_mismatch",
                )

                # 4) m2_long_context_K16 on exact same anchor windows
                seed_everything(eval_seed)
                model_k16 = _build_base_world_model(
                    config, action_spec, max_context_length=16
                ).to(dev)
                opt_k16 = _build_optimizer(
                    model_k16.online_parameters(), config.training
                )
                trainer_k16 = M2Trainer(
                    model_k16,
                    optimizer=opt_k16,
                    config=_build_trainer_config(config),
                    output_dir=seed_dir / "m2_long_context_K16",
                )
                trainer_k16.train(
                    train_sampler_k16,
                    val_sampler_k16,
                    num_steps=config.training.num_steps,
                    batch_size=config.training.batch_size,
                    val_every=config.training.val_every,
                    checkpoint_every=config.training.checkpoint_every,
                    seed=eval_seed,
                    config_dict=config.to_dict(),
                    split_metadata={
                        "train_episode_keys": [list(k) for k in train_keys],
                        "val_episode_keys": [list(k) for k in val_keys],
                    },
                )
                save_checkpoint(
                    seed_dir / "m2_long_context_K16" / "checkpoints" / "final_model.pt",
                    world_model=model_k16,
                    optimizer=opt_k16,
                    step=trainer_k16.step,
                    config=config.to_dict(),
                    split_metadata={"env_id": config.env.env_id},
                    overwrite=True,
                )
                eval_k16 = trainer_k16.evaluate(
                    val_sampler_k16,
                    batch_size=config.training.batch_size,
                    eval_seed=eval_seed,
                    shuffle_actions=False,
                )

                zeroed_loss = float(eval_zeroed["val_loss"])
                raw_conds: dict[str, dict[str, float]] = {
                    "no_memory": no_mem_eval,
                    "zeroed_memory_bridge": eval_zeroed,
                    "episodic_uniform_no_surprise": eval_unif,
                    "episodic_surprise_prioritized": eval_surp,
                    "retrieval_shuffled_control": eval_shuffled,
                    "action_mismatch_retrieval": eval_mismatch,
                    "m2_long_context_K16": eval_k16,
                }
                seed_conds: dict[str, dict[str, float]] = {}
                for cond_name, metrics in raw_conds.items():
                    enriched = {k: float(v) for k, v in metrics.items()}
                    enriched["static_toggle_h1"] = float(metrics["val_1step_loss"])
                    enriched["distinct_outcome_top1"] = float(
                        metrics.get("val_retrieval_hit_rate", 0.0)
                    )
                    enriched["delta_from_zeroed_bridge"] = (
                        float(metrics["val_loss"]) - zeroed_loss
                    )
                    seed_conds[cond_name] = enriched

                seed_payload = {
                    "seed": int(eval_seed),
                    "store_stats": {
                        "surprise": pop_surp,
                        "uniform": pop_unif,
                        "episodic_store_path": str(store_path),
                    },
                    "conditions": seed_conds,
                }
                (seed_dir / "seed_results.json").write_text(
                    json.dumps(seed_payload, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                per_seed_results.append(seed_conds)

            aggregate = _aggregate_condition_stats(per_seed_results)
            conditions_summary: dict[str, dict[str, Any]] = {}
            for cond in M3_ABLATION_CONDITIONS:
                flat: dict[str, Any] = {}
                for m_name, stats in aggregate[cond].items():
                    flat[f"{m_name}_mean"] = stats["mean"]
                    flat[f"{m_name}_std"] = stats["std"]
                flat["metrics"] = aggregate[cond]
                conditions_summary[cond] = flat

            results: dict[str, Any] = {
                "experiment_name": config.experiment_name,
                "milestone": config.milestone,
                "env_id": config.env.env_id,
                "eval_seeds": list(config.eval_seeds),
                "condition_names": list(M3_ABLATION_CONDITIONS),
                "conditions": conditions_summary,
                "calibration": calibration_payload,
                "split_metadata": {
                    "num_train_episodes": len(train_keys),
                    "num_val_episodes": len(val_keys),
                    "train_episode_keys": [list(k) for k in train_keys],
                    "val_episode_keys": [list(k) for k in val_keys],
                    "counterfactual_index_path": (
                        str(cf_index_path) if cf_index_path is not None else None
                    ),
                },
                "per_seed": {
                    str(s): res
                    for s, res in zip(config.eval_seeds, per_seed_results, strict=True)
                },
                "aggregate": aggregate,
            }
            results_path = output_dir / "experiment_results.json"
            results_path.write_text(
                json.dumps(results, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            save_run_metadata(
                output_dir,
                config,  # type: ignore[arg-type]
                seed_state,
                extra={
                    "action_space_spec": action_spec.to_dict(),
                    "calibration_path": str(cal_path),
                    "results_path": str(results_path),
                },
            )
            return results
        finally:
            store.close()
    finally:
        _close_logger_handlers(logger)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run M3 Phase A episodic-memory ablation experiment."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m3_minigrid_phase_a.yaml"),
        help="Path to M3 YAML experiment configuration.",
    )
    parser.add_argument(
        "--force-recollect",
        action="store_true",
        help="Recollect episodes even if replay_dir already exists.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_m3_config(args.config)
    run_m3_experiment(config, force_recollect=args.force_recollect)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
