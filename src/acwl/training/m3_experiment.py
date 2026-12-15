"""End-to-end M3 Phase A multi-seed ablation runner and artifact persistence."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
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
    evaluate_counterfactual_ranking,
    evaluate_static_toggle_h1,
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


def _sanitize_json_obj(obj: Any) -> Any:
    """Recursively replace non-finite floats with ``None`` for strict JSON output."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


def _split_three_way_counterfactual(
    episodes_meta: Sequence[dict[str, Any]],
    *,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[
    tuple[EpisodeKey, ...],
    tuple[EpisodeKey, ...],
    tuple[EpisodeKey, ...],
    dict[str, list[str]],
]:
    """Partition counterfactual episodes into 3 ``starting_state_id``-disjoint splits (R10)."""
    state_to_keys: dict[str, list[EpisodeKey]] = {}
    for ep in episodes_meta:
        s_id = ep.get("starting_state_id")
        if not isinstance(s_id, str) or not s_id:
            raise ValueError("Every counterfactual episode must have a non-empty starting_state_id")
        raw_key = ep.get("episode_key")
        if raw_key is not None:
            if not isinstance(raw_key, (list, tuple)) or len(raw_key) != 3:
                raise ValueError(f"Invalid counterfactual episode_key: {raw_key!r}")
            ep_key: EpisodeKey = (str(raw_key[0]), str(raw_key[1]), int(raw_key[2]))
        elif "env_id" in ep and "run_id" in ep and "episode_id" in ep:
            ep_key = (str(ep["env_id"]), str(ep["run_id"]), int(ep["episode_id"]))
        else:
            raise ValueError(f"Counterfactual entry missing episode identity: {ep!r}")
        state_to_keys.setdefault(s_id, []).append(ep_key)

    unique_states = sorted(state_to_keys.keys())
    n_states = len(unique_states)
    if n_states < 3:
        raise ValueError(
            f"Cannot form a valid 3-way train/val/test counterfactual split: "
            f"need >= 3 distinct starting_state_ids, got {n_states}"
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_states)
    shuffled_states = [unique_states[int(i)] for i in perm]

    n_val = max(1, min(int(round(val_fraction * n_states)), n_states - 2))
    n_test = max(1, min(int(round(test_fraction * n_states)), n_states - 1 - n_val))
    n_train = n_states - n_val - n_test
    if n_train < 1 or n_val < 1 or n_test < 1:
        raise ValueError(
            f"Invalid 3-way split counts: train={n_train}, val={n_val}, test={n_test}"
        )

    train_states = sorted(shuffled_states[:n_train])
    val_states = sorted(shuffled_states[n_train : n_train + n_val])
    test_states = sorted(shuffled_states[n_train + n_val :])

    if (
        (set(train_states) & set(val_states))
        or (set(train_states) & set(test_states))
        or (set(val_states) & set(test_states))
    ):
        raise RuntimeError("starting_state_id overlap across train/val/test splits")

    train_keys = tuple(k for s in train_states for k in sorted(state_to_keys[s]))
    val_keys = tuple(k for s in val_states for k in sorted(state_to_keys[s]))
    test_keys = tuple(k for s in test_states for k in sorted(state_to_keys[s]))
    return (
        train_keys,
        val_keys,
        test_keys,
        {
            "train_starting_state_ids": train_states,
            "val_starting_state_ids": val_states,
            "test_starting_state_ids": test_states,
        },
    )


def _split_three_way_episodes(
    store: EpisodeReplayStore,
    *,
    env_id: str,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[tuple[EpisodeKey, ...], tuple[EpisodeKey, ...], tuple[EpisodeKey, ...]]:
    """Partition non-counterfactual episodes into 3 strictly disjoint ``EpisodeKey`` splits."""
    all_keys = sorted(
        {
            (str(m["env_id"]), str(m["run_id"]), int(m["episode_id"]))
            for m in store._meta_records
            if str(m["env_id"]) == env_id
        }
    )
    n_eps = len(all_keys)
    if n_eps < 3:
        raise ValueError(
            f"Cannot form a valid 3-way train/val/test episode split: need >= 3 episodes, got {n_eps}"
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_eps)
    shuffled = [all_keys[int(i)] for i in perm]
    n_val = max(1, min(int(round(val_fraction * n_eps)), n_eps - 2))
    n_test = max(1, min(int(round(test_fraction * n_eps)), n_eps - 1 - n_val))
    n_train = n_eps - n_val - n_test
    if n_train < 1 or n_val < 1 or n_test < 1:
        raise ValueError(
            f"Invalid 3-way episode split counts: train={n_train}, val={n_val}, test={n_test}"
        )
    return (
        tuple(sorted(shuffled[:n_train])),
        tuple(sorted(shuffled[n_train : n_train + n_val])),
        tuple(sorted(shuffled[n_train + n_val :])),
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
    tuple[EpisodeKey, ...],
    dict[str, list[str]],
    Path | None,
]:
    """Load or collect replay data and build 3-way disjoint train/val/test splits (R10)."""
    replay_dir = Path(config.training.replay_dir)
    cf_index_path: Path | None = (
        Path(config.counterfactual_index_path)
        if config.counterfactual_index_path is not None
        else None
    )

    adapter = build_env_adapter(config.env)
    split_state_meta: dict[str, list[str]] = {
        "train_starting_state_ids": [],
        "val_starting_state_ids": [],
        "test_starting_state_ids": [],
    }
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
            raw_entries = cf_payload.get("samples") or cf_payload.get("episodes")
            if raw_entries:
                train_keys, val_keys, test_keys, split_state_meta = (
                    _split_three_way_counterfactual(
                        raw_entries,
                        val_fraction=config.training.val_fraction,
                        test_fraction=config.test_fraction,
                        seed=config.training.seed,
                    )
                )
            elif "test_episode_keys" in cf_payload:
                train_keys = tuple(tuple(k) for k in cf_payload["train_episode_keys"])  # type: ignore[misc]
                val_keys = tuple(tuple(k) for k in cf_payload["val_episode_keys"])  # type: ignore[misc]
                test_keys = tuple(tuple(k) for k in cf_payload["test_episode_keys"])  # type: ignore[misc]
            else:
                raise ValueError(
                    f"Counterfactual index at {cf_index_path} cannot form a 3-way train/val/test split"
                )
        elif (replay_dir / "transitions.jsonl").exists() and not force_recollect:
            logger.info("Loading existing replay store from %s", replay_dir)
            store = EpisodeReplayStore.load(replay_dir)
            train_keys, val_keys, test_keys = _split_three_way_episodes(
                store,
                env_id=config.env.env_id,
                val_fraction=config.training.val_fraction,
                test_fraction=config.test_fraction,
                seed=config.training.seed,
            )
        elif config.env.backend == "minigrid" and (
            counterfactual_num_states is None or counterfactual_num_states > 0
        ):
            from acwl.data.counterfactual import collect_minigrid_counterfactual_dataset
            num_states = (
                counterfactual_num_states
                if counterfactual_num_states is not None
                else max(6, min(20, config.training.collect_episodes // 3 or 6))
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
            cf_payload = json.loads(cf_res.index_path.read_text(encoding="utf-8"))
            cf_entries = cf_payload.get("samples") or cf_payload.get("episodes")
            if not cf_entries:
                raise ValueError("Collected counterfactual index contains no samples")
            train_keys, val_keys, test_keys, split_state_meta = (
                _split_three_way_counterfactual(
                    cf_entries,
                    val_fraction=config.training.val_fraction,
                    test_fraction=config.test_fraction,
                    seed=config.training.seed,
                )
            )
            cf_index_path = cf_res.index_path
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
            train_keys, val_keys, test_keys = _split_three_way_episodes(
                store,
                env_id=config.env.env_id,
                val_fraction=config.training.val_fraction,
                test_fraction=config.test_fraction,
                seed=config.training.seed,
            )
    finally:
        adapter.close()

    if not train_keys or not val_keys or not test_keys:
        raise ValueError(
            f"All 3 splits must be non-empty; got train={len(train_keys)}, val={len(val_keys)}, test={len(test_keys)}"
        )
    if (
        (set(train_keys) & set(val_keys))
        or (set(train_keys) & set(test_keys))
        or (set(val_keys) & set(test_keys))
    ):
        raise RuntimeError("EpisodeKey overlap detected across train/val/test splits")
    return store, action_spec, train_keys, val_keys, test_keys, split_state_meta, cf_index_path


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
        max_sources_per_record=config.memory.max_sources_per_record,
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
            finite = arr[np.isfinite(arr)]
            if finite.size == 0:
                cond_stats[m_name] = {"mean": float("nan"), "std": float("nan")}
            else:
                cond_stats[m_name] = {
                    "mean": float(np.mean(finite)),
                    "std": float(np.std(finite, ddof=0)),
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

        (
            store,
            action_spec,
            train_keys,
            val_keys,
            test_keys,
            split_state_meta,
            cf_index_path,
        ) = _prepare_replay_and_splits(
            config,
            logger,
            force_recollect=force_recollect,
            counterfactual_num_states=counterfactual_num_states,
        )
        split_membership_payload: dict[str, Any] = {
            "num_train_episodes": len(train_keys),
            "num_val_episodes": len(val_keys),
            "num_test_episodes": len(test_keys),
            "train_episode_keys": [list(k) for k in train_keys],
            "val_episode_keys": [list(k) for k in val_keys],
            "test_episode_keys": [list(k) for k in test_keys],
            "train_starting_state_ids": split_state_meta["train_starting_state_ids"],
            "val_starting_state_ids": split_state_meta["val_starting_state_ids"],
            "test_starting_state_ids": split_state_meta["test_starting_state_ids"],
            "counterfactual_index_path": (
                str(cf_index_path) if cf_index_path is not None else None
            ),
        }
        (output_dir / "split_membership.json").write_text(
            json.dumps(split_membership_payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        effective_cf_index_path = cf_index_path
        if cf_index_path is not None:
            cf_raw = json.loads(cf_index_path.read_text(encoding="utf-8"))
            if isinstance(cf_raw, dict) and isinstance(cf_raw.get("samples"), list):
                ep_to_split: dict[EpisodeKey, Literal["train", "val", "test"]] = {}
                for k in train_keys:
                    ep_to_split[k] = "train"
                for k in val_keys:
                    ep_to_split[k] = "val"
                for k in test_keys:
                    ep_to_split[k] = "test"

                state_to_split: dict[str, Literal["train", "val", "test"]] = {}
                for s_id in split_state_meta["train_starting_state_ids"]:
                    state_to_split[s_id] = "train"
                for s_id in split_state_meta["val_starting_state_ids"]:
                    state_to_split[s_id] = "val"
                for s_id in split_state_meta["test_starting_state_ids"]:
                    state_to_split[s_id] = "test"

                def _rewrite_sample_split(
                    sample: Mapping[str, Any],
                    expected_sid: str | None = None,
                ) -> tuple[dict[str, Any], EpisodeKey, str, Literal["train", "val", "test"]]:
                    s_copy = dict(sample)
                    if "episode_key" in s_copy:
                        rk = s_copy["episode_key"]
                        ep_k: EpisodeKey = (str(rk[0]), str(rk[1]), int(rk[2]))
                    else:
                        ep_k = (
                            str(s_copy["env_id"]),
                            str(s_copy["run_id"]),
                            int(s_copy["episode_id"]),
                        )
                    if ep_k not in ep_to_split:
                        raise ValueError(
                            f"Counterfactual sample episode {ep_k} missing from 3-way split assignment"
                        )
                    assigned_split = ep_to_split[ep_k]
                    s_id_val = str(s_copy["starting_state_id"])
                    if expected_sid is not None and s_id_val != expected_sid:
                        raise ValueError(
                            f"Nested sample starting_state_id ({s_id_val!r}) != group starting_state_id ({expected_sid!r})"
                        )
                    if state_to_split and state_to_split.get(s_id_val) != assigned_split:
                        raise ValueError(
                            f"Counterfactual state/episode split mismatch for {ep_k} ({s_id_val!r})"
                        )
                    s_copy["split"] = assigned_split
                    return s_copy, ep_k, s_id_val, assigned_split

                flat_meta_by_ep: dict[EpisodeKey, tuple[str, Literal["train", "val", "test"]]] = {}
                updated_samples = []
                for sample in cf_raw["samples"]:
                    s_copy, ep_k, s_id_val, assigned_split = _rewrite_sample_split(sample)
                    flat_meta_by_ep[ep_k] = (s_id_val, assigned_split)
                    updated_samples.append(s_copy)

                updated_groups = []
                if isinstance(cf_raw.get("groups"), list):
                    for grp in cf_raw["groups"]:
                        g_copy = dict(grp)
                        g_sid = str(g_copy["starting_state_id"])
                        g_split: Literal["train", "val", "test"] | None = state_to_split.get(g_sid)
                        nested_updated = []
                        for nested in g_copy.get("samples", []):
                            n_copy, ep_k, n_sid, n_split = _rewrite_sample_split(
                                nested, expected_sid=g_sid
                            )
                            if g_split is None:
                                g_split = n_split
                            elif g_split != n_split:
                                raise ValueError(
                                    f"Inconsistent nested sample split {n_split!r} vs group split {g_split!r}"
                                )
                            if ep_k not in flat_meta_by_ep or flat_meta_by_ep[ep_k] != (n_sid, n_split):
                                raise ValueError(
                                    f"Nested sample {ep_k} disagrees with flat samples list"
                                )
                            nested_updated.append(n_copy)
                        if g_split is None:
                            raise ValueError(
                                f"Cannot determine 3-way split for counterfactual group {g_sid!r}"
                            )
                        g_copy["split"] = g_split
                        g_copy["samples"] = nested_updated
                        updated_groups.append(g_copy)

                cf_3way = dict(cf_raw)
                cf_3way["samples"] = updated_samples
                if isinstance(cf_raw.get("groups"), list):
                    cf_3way["groups"] = updated_groups
                cf_3way["train_episode_keys"] = [list(k) for k in train_keys]
                cf_3way["val_episode_keys"] = [list(k) for k in val_keys]
                cf_3way["test_episode_keys"] = [list(k) for k in test_keys]
                cf_3way["train_starting_state_ids"] = split_state_meta["train_starting_state_ids"]
                cf_3way["val_starting_state_ids"] = split_state_meta["val_starting_state_ids"]
                cf_3way["test_starting_state_ids"] = split_state_meta["test_starting_state_ids"]
                if "num_train_states" in cf_3way:
                    cf_3way["num_train_states"] = len(split_state_meta["train_starting_state_ids"])
                if "num_val_states" in cf_3way:
                    cf_3way["num_val_states"] = len(split_state_meta["val_starting_state_ids"])
                if "num_test_states" in cf_3way or split_state_meta["test_starting_state_ids"]:
                    cf_3way["num_test_states"] = len(split_state_meta["test_starting_state_ids"])
                effective_cf_index_path = output_dir / "counterfactual_3way_index.json"
                effective_cf_index_path.write_text(
                    json.dumps(cf_3way, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
        try:
            train_sampler = M3ReplaySampler(
                store,
                context_length=config.model.context_length,
                horizon=config.loss.prediction_horizon,
                split_tag="train",
                episode_keys=train_keys,
                counterfactual_index_path=effective_cf_index_path,
            )
            val_sampler = M3ReplaySampler(
                store,
                context_length=config.model.context_length,
                horizon=config.loss.prediction_horizon,
                split_tag="val",
                episode_keys=val_keys,
                counterfactual_index_path=effective_cf_index_path,
            )
            test_sampler = M3ReplaySampler(
                store,
                context_length=config.model.context_length,
                horizon=config.loss.prediction_horizon,
                split_tag="test",
                episode_keys=test_keys,
                counterfactual_index_path=effective_cf_index_path,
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
            test_sampler_k16 = ReplaySequenceSampler(
                store,
                context_length=16,
                horizon=config.loss.prediction_horizon,
                episode_keys=test_keys,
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
                cal_bridge = _build_bridge(config).to(dev)
                cal_res = calibrate_memory_on_val(
                    base_model,
                    cal_bridge,
                    train_sampler,
                    val_sampler,
                    key_grid_sizes=config.memory.calibration_key_grid_candidates,  # type: ignore[arg-type]
                    sim_floors=config.memory.calibration_sim_floor_candidates,
                    tau_outcome_dedups=config.memory.calibration_tau_outcome_candidates,
                    capacity=config.memory.capacity,
                    value_grid_size=config.memory.value_grid_size,
                    top_m=config.memory.top_m,
                    temperature=config.memory.temperature,
                    tau_dedup=config.memory.tau_dedup,
                    tau_insert=config.memory.tau_insert,
                    max_sources_per_record=config.memory.max_sources_per_record,
                    use_surprise=True,
                    batch_size=config.training.batch_size,
                    calibration_train_steps=config.memory.calibration_train_steps,
                    learning_rate=config.training.learning_rate,
                    weight_decay=config.training.weight_decay,
                    grad_clip_norm=config.training.grad_clip_norm,
                    one_step_weight=config.loss.one_step_weight,
                    huber_delta=config.loss.huber_delta,
                    normalize_features=config.model.normalize_features,
                    horizon_weights=config.loss.horizon_weights,
                    calibration_seed=config.training.seed,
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
                    test_sampler,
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
                    test_sampler,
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
                    test_sampler,
                    batch_size=config.training.batch_size,
                    eval_seed=eval_seed,
                    mode="normal",
                )
                eval_zeroed = trainer_surp.evaluate(
                    test_sampler,
                    batch_size=config.training.batch_size,
                    eval_seed=eval_seed,
                    mode="zeroed_bridge",
                )
                eval_shuffled = trainer_surp.evaluate(
                    test_sampler,
                    batch_size=config.training.batch_size,
                    eval_seed=eval_seed,
                    mode="retrieval_shuffled",
                )
                eval_mismatch = trainer_surp.evaluate(
                    test_sampler,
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
                    test_sampler_k16,
                    batch_size=config.training.batch_size,
                    eval_seed=eval_seed,
                    shuffle_actions=False,
                )

                zeroed_loss = float(eval_zeroed["val_loss"])
                cond_specs: dict[
                    str,
                    tuple[
                        dict[str, float],
                        WorldModel | MemoryAugmentedWorldModel,
                        Any,
                        str,
                    ],
                ] = {
                    "no_memory": (no_mem_eval, no_mem_model, test_sampler, "normal"),
                    "zeroed_memory_bridge": (
                        eval_zeroed,
                        model_surp,
                        test_sampler,
                        "zeroed_bridge",
                    ),
                    "episodic_uniform_no_surprise": (
                        eval_unif,
                        model_unif,
                        test_sampler,
                        "normal",
                    ),
                    "episodic_surprise_prioritized": (
                        eval_surp,
                        model_surp,
                        test_sampler,
                        "normal",
                    ),
                    "retrieval_shuffled_control": (
                        eval_shuffled,
                        model_surp,
                        test_sampler,
                        "retrieval_shuffled",
                    ),
                    "action_mismatch_retrieval": (
                        eval_mismatch,
                        model_surp,
                        test_sampler,
                        "action_mismatch",
                    ),
                    "m2_long_context_K16": (
                        eval_k16,
                        model_k16,
                        test_sampler_k16,
                        "normal",
                    ),
                }
                seed_conds: dict[str, dict[str, float]] = {}
                for cond_name, (metrics, cond_model, cond_sampler, cond_mode) in cond_specs.items():
                    enriched = {k: float(v) for k, v in metrics.items()}
                    toggle_res = evaluate_static_toggle_h1(
                        cond_model,
                        cond_sampler,
                        action_names=action_spec.action_names,
                        batch_size=config.training.batch_size,
                        eval_seed=eval_seed,
                        normalize_features=config.model.normalize_features,
                        huber_delta=config.loss.huber_delta,
                        mode=cond_mode,
                        device=dev,
                    )
                    cf_res = evaluate_counterfactual_ranking(
                        cond_model,
                        cond_sampler,
                        anchor_step_by_episode=test_sampler.anchor_step_by_episode,
                        starting_state_id_by_episode=test_sampler.starting_state_id_by_episode,
                        batch_size=config.training.batch_size,
                        eval_seed=eval_seed,
                        normalize_features=config.model.normalize_features,
                        huber_delta=config.loss.huber_delta,
                        mode=cond_mode,
                        device=dev,
                    )
                    enriched.update(toggle_res)
                    enriched.update(cf_res)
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
                    json.dumps(_sanitize_json_obj(seed_payload), indent=2, sort_keys=True),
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
                "split_metadata": split_membership_payload,
                "per_seed": {
                    str(s): res
                    for s, res in zip(config.eval_seeds, per_seed_results, strict=True)
                },
                "aggregate": aggregate,
            }
            results_path = output_dir / "experiment_results.json"
            results_path.write_text(
                json.dumps(_sanitize_json_obj(results), indent=2, sort_keys=True),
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
