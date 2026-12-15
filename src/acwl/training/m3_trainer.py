"""M3 Mode-1 world-model trainer, store population, val calibration, and evaluator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from acwl.data.storage import EpisodeKey
from acwl.memory.episodic import EpisodicMemoryStore
from acwl.memory.keys import compute_outcome_delta, project_spatial_key
from acwl.memory.ops import canonical_device, validate_finite_float, validate_int
from acwl.memory.retriever import MemoryRetriever
from acwl.memory.surprise import SurpriseScorer
from acwl.models.memory_bridge import MemoryConditionedBridge
from acwl.models.memory_world_model import MemoryAugmentedWorldModel
from acwl.models.world_model import WorldModel, _extract_hw
from acwl.seeding import seed_everything
from acwl.training.losses import (
    _validate_finite_float,
    compute_horizon_weights,
    compute_world_model_loss,
)
from acwl.training.m3_dataset import M3ReplaySampler, M3SequenceBatch
from acwl.training.metrics import (
    InvalidBatchError,
    check_finite_loss_and_grads,
    compute_latent_diagnostics,
    detect_collapse,
)
from acwl.training.trainer import TrainerConfig, _snapshot_optimizer_tensors

_ALLOWED_EVAL_MODES = (
    "normal",
    "zeroed_bridge",
    "retrieval_shuffled",
    "action_mismatch",
    "random_retrieval",
    "irrelevant_state",
    "memory_content_permutation",
)


@dataclass(frozen=True)
class CalibrationResult:
    """Result of validation-only M3 memory hyperparameter calibration."""

    best_key_grid_size: Literal[2, 4]
    best_sim_floor: float
    best_tau_outcome_dedup: float
    best_val_loss: float
    trials: tuple[dict[str, float | int], ...]
    rebuilt_store: EpisodicMemoryStore


def _build_reward_lookup(sampler: M3ReplaySampler) -> dict[tuple[EpisodeKey, int], float]:
    """Build ``(episode_key, step_id) -> reward`` lookup from the underlying replay store."""
    lookup: dict[tuple[EpisodeKey, int], float] = {}
    for meta in sampler._store._meta_records:
        ep_key: EpisodeKey = (
            str(meta["env_id"]),
            str(meta["run_id"]),
            int(meta["episode_id"]),
        )
        step_id = int(meta["step_id"])
        lookup[(ep_key, step_id)] = float(meta.get("reward", 0.0))
    return lookup


@torch.no_grad()
def populate_episodic_store(
    base_model: WorldModel,
    train_sampler: M3ReplaySampler,
    episodic_store: EpisodicMemoryStore,
    *,
    use_surprise: bool = True,
    surprise_scorer: SurpriseScorer | None = None,
    batch_size: int = 32,
    encoder_step: int = 0,
    device: str | torch.device = "cpu",
    force_insert: bool = False,
) -> dict[str, int]:
    """Populate ``episodic_store`` strictly from ``train_sampler`` under ``torch.no_grad()``.

    Iterates deterministically (``shuffle=False``) over ``train_sampler`` (which must have
    ``split_tag == 'train'``), encodes frozen ``E_xi`` keys and compact outcome deltas,
    computes 1-step ``base_model`` prediction errors, scores surprise via ``SurpriseScorer``
    (or uniform ``0.0`` when ``use_surprise=False``), and inserts with ``split_tag='train'``.
    """
    if not isinstance(base_model, WorldModel):
        raise TypeError(f"base_model must be a WorldModel, got {type(base_model).__name__}")
    if not isinstance(train_sampler, M3ReplaySampler):
        raise TypeError(
            f"train_sampler must be an M3ReplaySampler, got {type(train_sampler).__name__}"
        )
    if train_sampler.split_tag != "train":
        raise ValueError(
            f"populate_episodic_store requires train_sampler.split_tag == 'train', "
            f"got {train_sampler.split_tag!r}"
        )
    if not isinstance(episodic_store, EpisodicMemoryStore):
        raise TypeError(
            f"episodic_store must be an EpisodicMemoryStore, got {type(episodic_store).__name__}"
        )
    if "train" not in episodic_store.allowed_splits:
        raise ValueError("episodic_store must allow 'train' split")
    if not isinstance(use_surprise, bool):
        raise TypeError(f"use_surprise must be a bool, got {type(use_surprise).__name__}")
    if not isinstance(force_insert, bool):
        raise TypeError(f"force_insert must be a bool, got {type(force_insert).__name__}")
    bsz = validate_int(batch_size, "batch_size", min_value=1)
    enc_step = validate_int(encoder_step, "encoder_step", min_value=0)

    target_dev = canonical_device(device)
    was_training = base_model.training
    base_model.to(target_dev)
    base_model.eval()

    scorer = surprise_scorer if surprise_scorer is not None else SurpriseScorer()
    reward_lookup = _build_reward_lookup(train_sampler)

    counts = {
        "inserted": 0,
        "merged": 0,
        "skipped_low_priority": 0,
        "already_present": 0,
    }
    logical_t = 0

    try:
        for batch in train_sampler.iter_batches(bsz, shuffle=False):
            batch_dev = batch.to(target_dev)
            h_img, w_img = _extract_hw(batch_dev.context_obs)
            grid_shape = base_model.online_encoder.grid_shape(h_img, w_img)

            last_ctx = batch_dev.context_obs[:, -1]
            first_tgt = batch_dev.target_obs[:, 0]
            target_cur = base_model.encode_target(last_ctx)
            target_next = base_model.encode_target(first_tgt)

            state_keys = project_spatial_key(
                target_cur, grid_shape, episodic_store.key_grid_size
            )
            outcome_deltas, _ = compute_outcome_delta(
                target_cur, target_next, grid_shape, episodic_store.value_grid_size
            )

            ctx_actions = (
                batch_dev.context_actions
                if batch_dev.context_actions.shape[1] > 0
                else None
            )
            z_ctx = base_model.encode_context(
                batch_dev.context_obs,
                context_actions=ctx_actions,
                context_mask=batch_dev.context_mask,
            )
            a_emb_0 = base_model.action_encoder(
                batch_dev.rollout_actions[:, 0], valid_mask=batch_dev.valid_mask[:, 0]
            )
            pred_1step = base_model.predictor.step(
                z_ctx, a_emb_0, grid_shape=grid_shape
            )

            bsz_cur = int(batch_dev.context_obs.shape[0])
            env_ids = [ep[0] for ep in batch_dev.episode_keys]
            if use_surprise:
                pred_errors = torch.zeros((bsz_cur,), dtype=torch.float32)
                surprises = torch.zeros((bsz_cur,), dtype=torch.float32)
                saliences = torch.zeros((bsz_cur,), dtype=torch.float32)
                env_groups: dict[str, list[int]] = {}
                for idx, env_id in enumerate(env_ids):
                    env_groups.setdefault(env_id, []).append(idx)
                for env_id, idxs in env_groups.items():
                    idx_t = torch.tensor(idxs, dtype=torch.int64, device=target_dev)
                    scored = scorer.score(
                        pred_1step.index_select(0, idx_t),
                        target_next.index_select(0, idx_t),
                        target_cur.index_select(0, idx_t),
                        env_id=env_id,
                        update_stats=True,
                    )
                    pred_errors[idxs] = scored.pred_error.detach().cpu()
                    surprises[idxs] = scored.surprise.detach().cpu()
                    saliences[idxs] = scored.salience.detach().cpu()
            else:
                pred_errors = torch.zeros((bsz_cur,), dtype=torch.float32)
                surprises = torch.zeros((bsz_cur,), dtype=torch.float32)
                saliences = torch.zeros((bsz_cur,), dtype=torch.float32)

            state_keys_cpu = state_keys.detach().cpu()
            deltas_cpu = outcome_deltas.detach().cpu()
            actions_cpu = batch_dev.rollout_actions[:, 0].detach().cpu().tolist()
            repeats_cpu = batch_dev.action_repeats[:, 0].detach().cpu().tolist()
            step_ids_cpu = batch_dev.step_ids[:, 0].detach().cpu().tolist()
            term_cpu = batch_dev.terminated[:, 0].detach().cpu().tolist()
            trunc_cpu = batch_dev.truncated[:, 0].detach().cpu().tolist()
            valid_cpu = batch_dev.valid_mask[:, 0].detach().cpu().tolist()

            for i in range(bsz_cur):
                if not valid_cpu[i]:
                    continue
                ep_key = batch_dev.episode_keys[i]
                step_id = int(step_ids_cpu[i])
                if (ep_key, step_id) in episodic_store._seen_transitions:
                    counts["already_present"] += 1
                    continue

                status = episodic_store.add(
                    env_id=ep_key[0],
                    split_tag="train",
                    episode_key=ep_key,
                    step_id=step_id,
                    starting_state_id=batch_dev.starting_state_ids[i],
                    obs_frame_id=batch_dev.context_obs_frame_ids[i][-1],
                    next_obs_frame_id=batch_dev.target_obs_frame_ids[i][0],
                    state_key=state_keys_cpu[i],
                    action_token=int(actions_cpu[i]),
                    action_repeat=int(repeats_cpu[i]),
                    outcome_delta_compact=deltas_cpu[i],
                    reward=reward_lookup.get((ep_key, step_id), 0.0),
                    terminated=bool(term_cpu[i]),
                    truncated=bool(trunc_cpu[i]),
                    pred_error=float(pred_errors[i].item()),
                    surprise=float(surprises[i].item()),
                    salience=float(saliences[i].item()),
                    encoder_step=enc_step,
                    force_insert=force_insert,
                )
                counts[status] += 1
    finally:
        base_model.train(was_training)

    counts["store_size"] = len(episodic_store)
    return counts


def calibrate_memory_on_val(
    base_model: WorldModel,
    bridge: MemoryConditionedBridge,
    train_sampler: M3ReplaySampler,
    val_sampler: M3ReplaySampler,
    *,
    key_grid_sizes: Sequence[Literal[2, 4]] = (2, 4),
    sim_floors: Sequence[float] = (0.0, 0.5, 0.75),
    tau_outcome_dedups: Sequence[float] = (0.90, 0.95, 0.99),
    capacity: int = 4096,
    value_grid_size: int = 2,
    top_m: int = 4,
    temperature: float = 0.1,
    tau_dedup: float = 0.97,
    tau_insert: float = 0.0,
    max_sources_per_record: int = 16,
    use_surprise: bool = True,
    batch_size: int = 32,
    calibration_train_steps: int = 25,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    grad_clip_norm: float = 1.0,
    one_step_weight: float = 0.5,
    huber_delta: float = 1.0,
    normalize_features: bool = True,
    horizon_weights: Sequence[float] | None = None,
    calibration_seed: int = 0,
    device: str | torch.device = "cpu",
) -> CalibrationResult:
    """Select ``(key_grid_size, sim_floor, tau_outcome_dedup)`` strictly on ``val_sampler``.

    For each candidate combination, populates a fresh ``'train'`` ``EpisodicMemoryStore``,
    clones the initial ``bridge`` weights + fresh AdamW optimizer from ``calibration_seed``,
    trains strictly on ``train_sampler`` for ``calibration_train_steps`` steps so the
    memory gate/bridge actually engages, and evaluates on ``val_sampler`` in ``eval()``
    mode without mutating the store or caller's ``bridge``.
    """
    if not isinstance(train_sampler, M3ReplaySampler) or train_sampler.split_tag != "train":
        raise ValueError("train_sampler must be an M3ReplaySampler with split_tag == 'train'")
    if not isinstance(val_sampler, M3ReplaySampler) or val_sampler.split_tag != "val":
        raise ValueError("val_sampler must be an M3ReplaySampler with split_tag == 'val'")
    if not key_grid_sizes or not sim_floors or not tau_outcome_dedups:
        raise ValueError("key_grid_sizes, sim_floors, and tau_outcome_dedups must be non-empty")

    train_steps = validate_int(calibration_train_steps, "calibration_train_steps", min_value=1)
    cal_seed = validate_int(calibration_seed, "calibration_seed", min_value=0)
    lr_val = _validate_finite_float(learning_rate, "learning_rate", strictly_positive=True)
    wd_val = _validate_finite_float(weight_decay, "weight_decay", min_value=0.0)
    dev = canonical_device(device)

    grid_vals: list[Literal[2, 4]] = []
    for gk in key_grid_sizes:
        gk_int = validate_int(gk, "key_grid_size")
        if gk_int not in (2, 4):
            raise ValueError(f"key_grid_size must be 2 or 4, got {gk_int}")
        grid_vals.append(gk_int)  # type: ignore[arg-type]

    floor_vals = sorted(
        {
            validate_finite_float(sf, "sim_floor", min_value=-1.0, max_value=1.0)
            for sf in sim_floors
        }
    )
    tau_vals = sorted(
        {
            validate_finite_float(td, "tau_outcome_dedup", min_value=-1.0, max_value=1.0)
            for td in tau_outcome_dedups
        }
    )

    init_bridge_state = {
        k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()
    }

    trials: list[dict[str, float | int]] = []
    best_key: tuple[float, int, float, float] | None = None
    best_combo: tuple[Literal[2, 4], float, float] | None = None
    best_store: EpisodicMemoryStore | None = None

    for g_k in grid_vals:
        for tau_out in tau_vals:
            store = EpisodicMemoryStore(
                capacity=capacity,
                latent_dim=base_model.latent_dim,
                key_grid_size=g_k,
                value_grid_size=value_grid_size,
                num_actions=base_model.num_actions,
                allowed_splits=("train",),
                tau_dedup=tau_dedup,
                tau_outcome_dedup=tau_out,
                tau_insert=tau_insert,
                max_sources_per_record=max_sources_per_record,
                seed=cal_seed,
                device=dev,
            )
            populate_episodic_store(
                base_model,
                train_sampler,
                store,
                use_surprise=use_surprise,
                batch_size=batch_size,
                device=dev,
            )
            for sim_floor in floor_vals:
                seed_everything(cal_seed)
                cand_bridge = copy.deepcopy(bridge)
                cand_bridge.load_state_dict(init_bridge_state)
                cand_bridge.to(dev)

                retriever = MemoryRetriever(
                    store,
                    top_m=top_m,
                    sim_floor=sim_floor,
                    temperature=temperature,
                    retrieval_scope="k0_only",
                )
                m3_model = MemoryAugmentedWorldModel(
                    base_model=base_model,
                    bridge=cand_bridge,
                    retriever=retriever,
                    key_grid_size=g_k,
                    value_grid_size=value_grid_size,
                    freeze_base_model=True,
                    retrieval_scope="k0_only",
                )
                opt = torch.optim.AdamW(
                    m3_model.online_parameters(), lr=lr_val, weight_decay=wd_val
                )
                trainer = M3Trainer(
                    m3_model,
                    optimizer=opt,
                    horizon_weights=horizon_weights,
                    huber_delta=huber_delta,
                    normalize_features=normalize_features,
                    one_step_weight=one_step_weight,
                    grad_clip_norm=grad_clip_norm,
                    device=dev,
                )
                cal_rng = np.random.default_rng(cal_seed)
                for _ in range(train_steps):
                    train_batch = train_sampler.sample_batch(batch_size, cal_rng)
                    trainer.train_step(train_batch)

                val_metrics = trainer.evaluate(
                    val_sampler,
                    batch_size=batch_size,
                    eval_seed=cal_seed,
                    mode="normal",
                )
                val_loss = float(val_metrics["val_loss"])
                alpha_final = float(cand_bridge.alpha_mem.detach().item())
                trials.append(
                    {
                        "key_grid_size": int(g_k),
                        "sim_floor": float(sim_floor),
                        "tau_outcome_dedup": float(tau_out),
                        "train_steps": int(train_steps),
                        "seed": int(cal_seed),
                        "val_loss": val_loss,
                        "val_1step_loss": float(val_metrics["val_1step_loss"]),
                        "val_retrieval_hit_rate": float(
                            val_metrics["val_retrieval_hit_rate"]
                        ),
                        "alpha_mem_final": alpha_final,
                        "store_size": int(len(store)),
                    }
                )
                cand_rank = (val_loss, int(g_k), float(tau_out), float(sim_floor))
                if best_key is None or cand_rank < best_key:
                    best_key = cand_rank
                    best_combo = (g_k, sim_floor, tau_out)
                    best_store = store

    assert best_combo is not None and best_store is not None and best_key is not None
    return CalibrationResult(
        best_key_grid_size=best_combo[0],
        best_sim_floor=best_combo[1],
        best_tau_outcome_dedup=best_combo[2],
        best_val_loss=float(best_key[0]),
        trials=tuple(trials),
        rebuilt_store=best_store,
    )


class M3Trainer:
    """Mode-1 trainer and evaluator for ``MemoryAugmentedWorldModel``."""

    def __init__(
        self,
        world_model: MemoryAugmentedWorldModel,
        *,
        optimizer: torch.optim.Optimizer,
        config: TrainerConfig | Any | None = None,
        horizon_weights: Sequence[float] | None = None,
        huber_delta: float = 1.0,
        normalize_features: bool = True,
        one_step_weight: float = 0.5,
        variance_gamma: float = 1.0,
        lambda_var: float = 0.0,
        lambda_cov: float = 0.0,
        grad_clip_norm: float = 1.0,
        device: str | torch.device = "cpu",
        output_dir: str | Path | None = None,
        scheduler: Any | None = None,
    ) -> None:
        if not isinstance(world_model, MemoryAugmentedWorldModel):
            raise TypeError(
                f"world_model must be a MemoryAugmentedWorldModel, got {type(world_model).__name__}"
            )
        if config is not None:
            horizon_weights = getattr(config, "horizon_weights", horizon_weights)
            huber_delta = getattr(config, "huber_delta", huber_delta)
            normalize_features = getattr(config, "normalize_features", normalize_features)
            one_step_weight = getattr(config, "one_step_weight", one_step_weight)
            variance_gamma = getattr(config, "variance_gamma", variance_gamma)
            lambda_var = getattr(config, "lambda_var", lambda_var)
            lambda_cov = getattr(config, "lambda_cov", lambda_cov)
            grad_clip_norm = getattr(config, "grad_clip_norm", grad_clip_norm)
            device = getattr(config, "device", device)

        self.device = canonical_device(device)
        self.world_model = world_model
        self.world_model.to(self.device)
        if self.world_model.retriever is not None:
            store_dev = self.world_model.retriever.store.device
            if store_dev != self.device:
                raise ValueError(
                    f"retriever.store device ({store_dev}) must match trainer device ({self.device})"
                )
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.output_dir = Path(output_dir) if output_dir is not None else None

        self.horizon_weights = horizon_weights
        self.huber_delta = _validate_finite_float(
            huber_delta, "huber_delta", strictly_positive=True
        )
        if not isinstance(normalize_features, bool):
            raise TypeError(
                f"normalize_features must be a bool, got {type(normalize_features).__name__}"
            )
        self.normalize_features = normalize_features
        self.one_step_weight = _validate_finite_float(
            one_step_weight, "one_step_weight", min_value=0.0
        )
        self.variance_gamma = _validate_finite_float(
            variance_gamma, "variance_gamma", strictly_positive=True
        )
        self.lambda_var = _validate_finite_float(lambda_var, "lambda_var", min_value=0.0)
        self.lambda_cov = _validate_finite_float(lambda_cov, "lambda_cov", min_value=0.0)
        self.grad_clip_norm = _validate_finite_float(
            grad_clip_norm, "grad_clip_norm", strictly_positive=True
        )

        self.step: int = 0
        self.last_collapse_warnings: list[str] = []

    def _validate_batch(self, batch: Any, *, require_train_split: bool) -> None:
        if not isinstance(batch, M3SequenceBatch):
            raise InvalidBatchError(
                f"batch must be an M3SequenceBatch, got {type(batch).__name__}"
            )
        if require_train_split and batch.split_tag != "train":
            raise InvalidBatchError(
                f"train_step requires batch.split_tag == 'train', got {batch.split_tag!r}"
            )
        if not bool(batch.valid_mask.any().item()):
            raise InvalidBatchError("valid_mask must contain at least one valid transition")
        if not bool(batch.valid_mask[:, 0].all().item()):
            raise InvalidBatchError("valid_mask[:, 0] must be all True for anchor step t")

        if batch.context_actions.numel() > 0 and bool((batch.context_actions < 0).any().item()):
            raise InvalidBatchError("context_actions must be non-negative")
        if bool((batch.rollout_actions[batch.valid_mask] < 0).any().item()):
            raise InvalidBatchError("rollout_actions on valid positions must be non-negative")

        num_actions = self.world_model.num_actions
        if batch.context_actions.numel() > 0 and bool(
            (batch.context_actions >= num_actions).any().item()
        ):
            raise InvalidBatchError(
                f"context_actions contain token >= num_actions ({num_actions})"
            )
        if bool((batch.rollout_actions[batch.valid_mask] >= num_actions).any().item()):
            raise InvalidBatchError(
                f"rollout_actions contain token >= num_actions ({num_actions})"
            )

    def _snapshot_store_state(self) -> tuple[int, int, torch.Tensor, torch.Tensor] | None:
        if self.world_model.retriever is None:
            return None
        store = self.world_model.retriever.store
        hit_counts, last_used = store.hit_count_snapshot()
        return (
            len(store),
            store.logical_clock,
            hit_counts,
            last_used,
        )

    def _assert_store_unchanged(
        self, pre_snapshot: tuple[int, int, torch.Tensor, torch.Tensor] | None
    ) -> None:
        if pre_snapshot is None or self.world_model.retriever is None:
            return
        store = self.world_model.retriever.store
        pre_n, pre_clk, pre_hits, pre_used = pre_snapshot
        if len(store) != pre_n:
            raise RuntimeError(
                f"evaluate() mutated episodic_store length ({pre_n} -> {len(store)})"
            )
        if store.logical_clock != pre_clk:
            raise RuntimeError(
                f"evaluate() mutated episodic_store logical_clock ({pre_clk} -> {store.logical_clock})"
            )
        post_hits, post_used = store.hit_count_snapshot()
        if not torch.equal(pre_hits, post_hits):
            raise RuntimeError("evaluate() mutated episodic_store hit_count")
        if not torch.equal(pre_used, post_used):
            raise RuntimeError("evaluate() mutated episodic_store last_used_step")

    def train_step(self, batch: M3SequenceBatch) -> dict[str, float]:
        """Run one Mode-1 optimization step updating strictly ``bridge`` parameters."""
        self._validate_batch(batch, require_train_split=True)
        batch_dev = batch.to(self.device)
        query_meta = batch_dev.to_query_metadata(for_training=True)

        pre_base_params = [
            p.detach().clone() for p in self.world_model.base_model.parameters()
        ]
        self.world_model.train(True)
        self.world_model.assert_target_isolated()

        ctx_actions = (
            batch_dev.context_actions
            if batch_dev.context_actions.shape[1] > 0
            else None
        )
        out = self.world_model(
            context_obs_hwc=batch_dev.context_obs,
            rollout_actions=batch_dev.rollout_actions,
            target_obs_hwc=batch_dev.target_obs,
            context_actions=ctx_actions,
            context_mask=batch_dev.context_mask,
            action_mask=batch_dev.valid_mask,
            action_repeats=batch_dev.action_repeats,
            query_meta=query_meta,
            eval_mode="normal",
        )
        if out.target_latents is None:
            raise RuntimeError(
                "world_model.forward must return target_latents when target_obs_hwc is given"
            )

        loss_res = compute_world_model_loss(
            out.z_context,
            out.pred_latents,
            out.target_latents,
            batch_dev.valid_mask,
            horizon_weights=self.horizon_weights,
            delta=self.huber_delta,
            normalize_features=self.normalize_features,
            one_step_weight=self.one_step_weight,
            gamma=self.variance_gamma,
            lambda_var=self.lambda_var,
            lambda_cov=self.lambda_cov,
        )

        self.optimizer.zero_grad(set_to_none=True)
        loss_res.total.backward()

        self.world_model.assert_target_isolated()
        grad_norm = check_finite_loss_and_grads(loss_res.total, self.world_model)  # type: ignore[arg-type]
        online_params = self.world_model.online_parameters()
        if online_params:
            torch.nn.utils.clip_grad_norm_(online_params, self.grad_clip_norm)

        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        ema_dist = self.world_model.ema_update(0.99)
        if ema_dist != 0.0:
            raise RuntimeError(f"Mode-1 ema_update must return 0.0, got {ema_dist}")

        for pre_p, post_p in zip(
            pre_base_params, self.world_model.base_model.parameters(), strict=True
        ):
            if not torch.equal(pre_p, post_p.detach()):
                raise RuntimeError(
                    "Mode-1 invariant violated: base_model parameter mutated during train_step"
                )

        diagnostics = compute_latent_diagnostics(
            out.z_context, out.pred_latents, out.target_latents, batch_dev.valid_mask
        )
        warnings = detect_collapse(diagnostics)
        self.last_collapse_warnings = warnings
        self.step += 1

        k0_hits = out.retrieval_hit_mask[:, 0]
        k0_sims = out.max_similarity[:, 0]
        k0_gates = out.gate_values[:, 0]
        hit_rate = float(k0_hits.to(dtype=torch.float32).mean().item())
        mean_top1_sim = (
            float(k0_sims[k0_hits].mean().item())
            if bool(k0_hits.any().item())
            else 0.0
        )
        gate_mean = float(k0_gates.abs().mean().item())

        metrics: dict[str, float] = {
            "step": float(self.step),
            "loss": float(loss_res.total.detach().item()),
            "pred_loss": float(loss_res.pred_loss.detach().item()),
            "one_step_loss": float(loss_res.one_step_loss.detach().item()),
            "reg_loss": float(loss_res.reg_total.detach().item()),
            "var_loss": float(loss_res.var_loss.detach().item()),
            "cov_loss": float(loss_res.cov_loss.detach().item()),
            "grad_norm": grad_norm,
            "ema_param_dist": ema_dist,
            "alpha_mem": float(self.world_model.bridge.alpha_mem.detach().item()),
            "retrieval_hit_rate": hit_rate,
            "mean_top1_sim": mean_top1_sim,
            "gate_activation_mean": gate_mean,
            "collapse_warning_count": float(len(warnings)),
        }
        for k_idx, h_val in enumerate(loss_res.per_horizon, start=1):
            metrics[f"loss_h{k_idx}"] = h_val
        metrics.update(diagnostics)
        return metrics

    @staticmethod
    def _shuffle_valid_actions(
        rollout_actions: torch.Tensor,
        valid_mask: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        shuffled = rollout_actions.clone()
        valid_vals = shuffled[valid_mask]
        n_valid = int(valid_vals.numel())
        if n_valid > 1:
            perm = torch.randperm(n_valid, generator=generator, device="cpu").to(
                device=valid_vals.device
            )
            shuffled[valid_mask] = valid_vals[perm]
        return shuffled

    def evaluate(
        self,
        val_sampler: M3ReplaySampler,
        *,
        batch_size: int,
        eval_seed: int = 0,
        mode: Literal[
            "normal",
            "zeroed_bridge",
            "retrieval_shuffled",
            "action_mismatch",
        ] = "normal",
        shuffle_actions: bool = False,
    ) -> dict[str, float]:
        """Evaluate deterministically under ``eval()`` + ``no_grad()`` with zero state mutation."""
        bsz = validate_int(batch_size, "batch_size", min_value=1)
        seed_val = validate_int(eval_seed, "eval_seed", min_value=0)
        if not isinstance(shuffle_actions, bool):
            raise TypeError(
                f"shuffle_actions must be a bool, got {type(shuffle_actions).__name__}"
            )
        if not isinstance(val_sampler, M3ReplaySampler):
            raise TypeError(
                f"val_sampler must be an M3ReplaySampler, got {type(val_sampler).__name__}"
            )
        if not isinstance(mode, str) or mode not in _ALLOWED_EVAL_MODES:
            raise ValueError(
                f"mode must be one of {_ALLOWED_EVAL_MODES}, got {mode!r}"
            )

        was_training = getattr(self.world_model, "training", False)
        pre_params = [p.detach().clone() for p in self.world_model.parameters()]
        pre_buffers = [b.detach().clone() for b in self.world_model.buffers()]
        pre_opt_tensors = _snapshot_optimizer_tensors(self.optimizer)
        pre_store = self._snapshot_store_state()

        shuffle_gen = torch.Generator(device="cpu").manual_seed(seed_val)
        horizon = val_sampler.horizon
        sum_loss_h = [0.0 for _ in range(horizon)]
        sum_counts_h = [0 for _ in range(horizon)]
        num_valid_windows = 0

        total_rows = 0
        total_hits = 0
        sum_hit_sim = 0.0
        sum_abs_gate = 0.0

        both_valid_count = 0
        both_valid_loss_h = [0.0 for _ in range(horizon)]
        both_valid_counts_h = [0 for _ in range(horizon)]

        z_context_chunks: list[torch.Tensor] = []
        pred_chunks: list[torch.Tensor] = []
        target_chunks: list[torch.Tensor] = []
        mask_chunks: list[torch.Tensor] = []

        self.world_model.eval()
        try:
            with torch.no_grad():
                for batch in val_sampler.iter_batches(bsz, shuffle=False):
                    self._validate_batch(batch, require_train_split=False)
                    batch_dev = batch.to(self.device)
                    query_meta = batch_dev.to_query_metadata(for_training=False)

                    rollout_acts = (
                        self._shuffle_valid_actions(
                            batch_dev.rollout_actions, batch_dev.valid_mask, shuffle_gen
                        )
                        if shuffle_actions
                        else batch_dev.rollout_actions
                    )
                    ctx_actions = (
                        batch_dev.context_actions
                        if batch_dev.context_actions.shape[1] > 0
                        else None
                    )
                    out = self.world_model(
                        context_obs_hwc=batch_dev.context_obs,
                        rollout_actions=rollout_acts,
                        target_obs_hwc=batch_dev.target_obs,
                        context_actions=ctx_actions,
                        context_mask=batch_dev.context_mask,
                        action_mask=batch_dev.valid_mask,
                        action_repeats=batch_dev.action_repeats,
                        query_meta=query_meta,
                        eval_mode=mode,
                        eval_seed=seed_val,
                    )
                    if out.target_latents is None:
                        raise RuntimeError(
                            "world_model.forward must return target_latents during evaluation"
                        )
                    loss_res = compute_world_model_loss(
                        out.z_context,
                        out.pred_latents,
                        out.target_latents,
                        batch_dev.valid_mask,
                        horizon_weights=self.horizon_weights,
                        delta=self.huber_delta,
                        normalize_features=self.normalize_features,
                        one_step_weight=self.one_step_weight,
                        gamma=self.variance_gamma,
                        lambda_var=self.lambda_var,
                        lambda_cov=self.lambda_cov,
                    )
                    for h_idx in range(horizon):
                        cnt = loss_res.valid_counts[h_idx]
                        sum_counts_h[h_idx] += cnt
                        sum_loss_h[h_idx] += loss_res.per_horizon[h_idx] * float(cnt)

                    bsz_cur = int(batch_dev.context_obs.shape[0])
                    total_rows += bsz_cur
                    k0_hits = out.retrieval_hit_mask[:, 0]
                    total_hits += int(k0_hits.sum().item())
                    if bool(k0_hits.any().item()):
                        sum_hit_sim += float(
                            out.max_similarity[:, 0][k0_hits].sum().item()
                        )
                    sum_abs_gate += float(out.gate_values[:, 0].abs().sum().item())

                    if mode == "action_mismatch":
                        normal_out = self.world_model(
                            context_obs_hwc=batch_dev.context_obs,
                            rollout_actions=rollout_acts,
                            target_obs_hwc=batch_dev.target_obs,
                            context_actions=ctx_actions,
                            context_mask=batch_dev.context_mask,
                            action_mask=batch_dev.valid_mask,
                            action_repeats=batch_dev.action_repeats,
                            query_meta=query_meta,
                            eval_mode="normal",
                            eval_seed=seed_val,
                        )
                        both_valid = (
                            normal_out.retrieval_hit_mask[:, 0]
                            & out.retrieval_hit_mask[:, 0]
                        )
                        bv_cnt = int(both_valid.sum().item())
                        both_valid_count += bv_cnt
                        if bv_cnt > 0:
                            bv_mask = batch_dev.valid_mask[both_valid]
                            if bool(bv_mask.any().item()):
                                bv_res = compute_world_model_loss(
                                    out.z_context[both_valid],
                                    out.pred_latents[both_valid],
                                    out.target_latents[both_valid],
                                    bv_mask,
                                    horizon_weights=self.horizon_weights,
                                    delta=self.huber_delta,
                                    normalize_features=self.normalize_features,
                                    one_step_weight=self.one_step_weight,
                                    gamma=self.variance_gamma,
                                    lambda_var=self.lambda_var,
                                    lambda_cov=self.lambda_cov,
                                )
                                for h_idx in range(horizon):
                                    cnt = bv_res.valid_counts[h_idx]
                                    both_valid_counts_h[h_idx] += cnt
                                    both_valid_loss_h[h_idx] += (
                                        bv_res.per_horizon[h_idx] * float(cnt)
                                    )

                    num_valid_windows += int(batch_dev.valid_mask.any(dim=1).sum().item())
                    z_context_chunks.append(out.z_context.detach().cpu())
                    pred_chunks.append(out.pred_latents.detach().cpu())
                    target_chunks.append(out.target_latents.detach().cpu())
                    mask_chunks.append(batch_dev.valid_mask.detach().cpu())

            post_params = list(self.world_model.parameters())
            post_buffers = list(self.world_model.buffers())
            post_opt_tensors = _snapshot_optimizer_tensors(self.optimizer)
            for pre_p, post_p in zip(pre_params, post_params, strict=True):
                if not torch.equal(pre_p, post_p.detach()):
                    raise RuntimeError("evaluate() mutated world_model parameters")
            for pre_b, post_b in zip(pre_buffers, post_buffers, strict=True):
                if not torch.equal(pre_b, post_b.detach()):
                    raise RuntimeError("evaluate() mutated world_model buffers")
            if len(pre_opt_tensors) != len(post_opt_tensors):
                raise RuntimeError("evaluate() mutated optimizer state size")
            for pre_o, post_o in zip(pre_opt_tensors, post_opt_tensors, strict=True):
                if not torch.equal(pre_o, post_o):
                    raise RuntimeError("evaluate() mutated optimizer state")
            self._assert_store_unchanged(pre_store)
        finally:
            self.world_model.train(was_training)

        weights = compute_horizon_weights(horizon, self.horizon_weights)
        active_weight_sum = 0.0
        weighted_loss_sum = 0.0
        per_horizon_val: list[float] = []
        for h_idx in range(horizon):
            cnt = sum_counts_h[h_idx]
            if cnt > 0:
                h_loss = sum_loss_h[h_idx] / float(cnt)
                w_h = float(weights[h_idx].item())
                weighted_loss_sum += w_h * h_loss
                active_weight_sum += w_h
            else:
                h_loss = 0.0
            per_horizon_val.append(h_loss)

        val_loss = (
            weighted_loss_sum / active_weight_sum if active_weight_sum > 0.0 else 0.0
        )
        val_1step_loss = per_horizon_val[0] if sum_counts_h[0] > 0 else 0.0

        all_z_ctx = torch.cat(z_context_chunks, dim=0)
        all_pred = torch.cat(pred_chunks, dim=0)
        all_target = torch.cat(target_chunks, dim=0)
        all_mask = torch.cat(mask_chunks, dim=0)
        diag = compute_latent_diagnostics(all_z_ctx, all_pred, all_target, all_mask)
        val_warnings = detect_collapse(diag)

        result: dict[str, float] = {
            "val_loss": val_loss,
            "val_1step_loss": val_1step_loss,
            "num_valid_windows": float(num_valid_windows),
            "val_retrieval_hit_rate": (
                float(total_hits) / float(total_rows) if total_rows > 0 else 0.0
            ),
            "val_mean_top1_sim": (
                sum_hit_sim / float(total_hits) if total_hits > 0 else 0.0
            ),
            "val_gate_activation_mean": (
                sum_abs_gate / float(total_rows) if total_rows > 0 else 0.0
            ),
            "val_collapse_warning_count": float(len(val_warnings)),
        }
        for k_idx, h_val in enumerate(per_horizon_val, start=1):
            result[f"val_loss_h{k_idx}"] = h_val
        result.update(diag)

        if mode == "action_mismatch":
            bv_w_sum = 0.0
            bv_loss_sum = 0.0
            bv_per_h: list[float] = []
            for h_idx in range(horizon):
                cnt = both_valid_counts_h[h_idx]
                if cnt > 0:
                    h_l = both_valid_loss_h[h_idx] / float(cnt)
                    w_h = float(weights[h_idx].item())
                    bv_loss_sum += w_h * h_l
                    bv_w_sum += w_h
                else:
                    h_l = 0.0
                bv_per_h.append(h_l)
            result["both_valid_count"] = float(both_valid_count)
            result["both_valid_val_loss"] = (
                bv_loss_sum / bv_w_sum if bv_w_sum > 0.0 else 0.0
            )
            result["both_valid_val_1step_loss"] = (
                bv_per_h[0] if both_valid_counts_h[0] > 0 else 0.0
            )

        return result

    def save_resume_checkpoint(
        self,
        path: str | Path,
        *,
        train_rng: np.random.Generator | None = None,
        seed: int = 0,
        condition: str = "",
        dataset_fingerprint: str = "",
        config_hash: str = "",
        git_commit: str = "",
        overwrite: bool = False,
    ) -> Path:
        """Atomically save full M3 training-resumption state (weights, optimizer, scheduler, RNGs)."""
        target = Path(path)
        if target.exists() and not overwrite:
            raise FileExistsError(f"Resume checkpoint already exists at {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        cpu_sd = {k: v.detach().cpu() for k, v in self.world_model.state_dict().items()}
        payload: dict[str, Any] = {
            "checkpoint_type": "m3_resume_v1",
            "step": int(self.step),
            "world_model_state_dict": cpu_sd,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            "train_rng_state": (
                train_rng.bit_generator.state if train_rng is not None else None
            ),
            "seed": int(seed),
            "condition": str(condition),
            "dataset_fingerprint": str(dataset_fingerprint),
            "config_hash": str(config_hash),
            "git_commit": str(git_commit),
        }
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                torch.save(payload, tmp_file)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        return target.resolve()

    def load_resume_checkpoint(
        self,
        path: str | Path,
    ) -> tuple[dict[str, Any], np.random.Generator | None]:
        """Restore full M3 training-resumption state (weights, optimizer, scheduler, step, RNGs)."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {src}")
        payload = torch.load(src, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("checkpoint_type") != "m3_resume_v1":
            raise ValueError(f"Invalid M3 resume checkpoint at {src}")

        self.world_model.load_state_dict(payload["world_model_state_dict"], strict=True)
        self.world_model.to(self.device)
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(self.device)
        if self.scheduler is not None and payload.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(payload["scheduler_state_dict"])

        self.step = validate_int(payload["step"], "step", min_value=0)
        random.setstate(payload["python_rng_state"])
        np.random.set_state(payload["numpy_rng_state"])
        torch.set_rng_state(payload["torch_rng_state"])
        if torch.cuda.is_available() and payload.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(payload["cuda_rng_state"])

        restored_gen: np.random.Generator | None = None
        if payload.get("train_rng_state") is not None:
            restored_gen = np.random.default_rng()
            restored_gen.bit_generator.state = payload["train_rng_state"]
        return payload, restored_gen

    def train(
        self,
        train_sampler: M3ReplaySampler,
        val_sampler: M3ReplaySampler | None,
        *,
        num_steps: int,
        batch_size: int,
        val_every: int,
        checkpoint_every: int,
        seed: int,
        config_dict: dict[str, Any],
        resume_from: str | Path | None = None,
        condition: str = "",
        dataset_fingerprint: str = "",
        git_commit: str = "",
    ) -> list[dict[str, float]]:
        """Run the Mode-1 M3 training loop with periodic validation, resumable checkpointing, and JSONL logs."""
        total_steps = validate_int(num_steps, "num_steps", min_value=0)
        bsz = validate_int(batch_size, "batch_size", min_value=1)
        val_interval = validate_int(val_every, "val_every", min_value=0)
        ckpt_interval = validate_int(checkpoint_every, "checkpoint_every", min_value=0)
        resolved_seed = validate_int(seed, "seed", min_value=0)
        cfg_hash = hashlib.sha256(
            json.dumps(config_dict, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

        if resume_from is not None:
            _, restored_rng = self.load_resume_checkpoint(resume_from)
            train_rng = (
                restored_rng
                if restored_rng is not None
                else np.random.default_rng(resolved_seed + self.step)
            )
        else:
            seed_everything(resolved_seed)
            train_rng = np.random.default_rng(resolved_seed + self.step)
        history: list[dict[str, float]] = []

        metrics_path: Path | None = None
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = self.output_dir / "metrics.jsonl"

        while self.step < total_steps:
            batch = train_sampler.sample_batch(bsz, train_rng)
            record = self.train_step(batch)

            is_final = self.step == total_steps
            if val_sampler is not None and val_interval > 0 and (
                self.step % val_interval == 0 or is_final
            ):
                val_metrics = self.evaluate(
                    val_sampler, batch_size=bsz, eval_seed=resolved_seed, mode="normal"
                )
                for key, val in val_metrics.items():
                    if key.startswith("val_") or key == "num_valid_windows":
                        record[key] = val
                    else:
                        record[f"val_{key}"] = val

            if self.output_dir is not None and ckpt_interval > 0 and (
                self.step % ckpt_interval == 0 or is_final
            ):
                ckpt_dir = self.output_dir / "checkpoints"
                step_ckpt = ckpt_dir / f"step_{self.step:06d}.pt"
                self.world_model.save_checkpoint(
                    step_ckpt,
                    step=self.step,
                    config=config_dict,
                    overwrite=True,
                )
                self.save_resume_checkpoint(
                    ckpt_dir / "resume_latest.pt",
                    train_rng=train_rng,
                    seed=resolved_seed,
                    condition=condition,
                    dataset_fingerprint=dataset_fingerprint,
                    config_hash=cfg_hash,
                    git_commit=git_commit,
                    overwrite=True,
                )

            if metrics_path is not None:
                clean_record = {
                    k: float(v) if math.isfinite(float(v)) else None
                    for k, v in record.items()
                }
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(clean_record, sort_keys=True) + "\n")

            history.append(record)

        return history


def _forward_1step_latents(
    model: WorldModel | MemoryAugmentedWorldModel,
    batch_dev: Any,
    *,
    mode: str = "normal",
    eval_seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``eval()`` 1-step forward for either ``WorldModel`` or ``MemoryAugmentedWorldModel``."""
    ctx_actions = (
        batch_dev.context_actions
        if batch_dev.context_actions.shape[1] > 0
        else None
    )
    if isinstance(model, MemoryAugmentedWorldModel):
        query_meta = batch_dev.to_query_metadata(for_training=False)
        out = model(
            context_obs_hwc=batch_dev.context_obs,
            rollout_actions=batch_dev.rollout_actions,
            target_obs_hwc=batch_dev.target_obs,
            context_actions=ctx_actions,
            context_mask=batch_dev.context_mask,
            action_mask=batch_dev.valid_mask,
            action_repeats=batch_dev.action_repeats,
            query_meta=query_meta,
            eval_mode=mode,  # type: ignore[arg-type]
            eval_seed=eval_seed,
        )
    else:
        out = model(
            context_obs_hwc=batch_dev.context_obs,
            rollout_actions=batch_dev.rollout_actions,
            target_obs_hwc=batch_dev.target_obs,
            context_actions=ctx_actions,
            context_mask=batch_dev.context_mask,
            action_mask=batch_dev.valid_mask,
        )
    if out.target_latents is None:
        raise RuntimeError("target_latents must be present when target_obs_hwc is passed")
    return out.pred_latents[:, 0], out.target_latents[:, 0]


def _pairwise_latent_huber(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    normalize_features: bool,
    huber_delta: float,
) -> torch.Tensor:
    """Compute per-sample 1-step Huber loss between ``pred [B, N, D]`` and ``target [B, N, D]``."""
    p = F.normalize(pred, p=2, dim=-1, eps=1e-8) if normalize_features else pred
    t = F.normalize(target, p=2, dim=-1, eps=1e-8) if normalize_features else target
    return F.huber_loss(p, t, reduction="none", delta=huber_delta).mean(dim=(-2, -1))


@torch.no_grad()
def evaluate_static_toggle_h1(
    model: WorldModel | MemoryAugmentedWorldModel,
    eval_sampler: Any,
    *,
    action_names: Sequence[str],
    batch_size: int = 32,
    eval_seed: int = 0,
    normalize_features: bool = True,
    huber_delta: float = 1.0,
    mode: str = "normal",
    static_diff_threshold: float = 1e-6,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Compute genuine 1-step prediction loss on static ``toggle`` transitions (R3)."""
    dev = canonical_device(device)
    toggle_idx: int | None = None
    for idx, name in enumerate(action_names):
        if isinstance(name, str) and name.strip().lower() == "toggle":
            toggle_idx = idx
            break
    if toggle_idx is None:
        return {
            "static_toggle_h1": float("nan"),
            "static_toggle_count": 0.0,
            "static_toggle_available": 0.0,
        }

    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_count = 0
    try:
        for batch in eval_sampler.iter_batches(batch_size, shuffle=False):
            batch_dev = batch.to(dev)
            valid_0 = batch_dev.valid_mask[:, 0]
            is_toggle = batch_dev.rollout_actions[:, 0] == toggle_idx
            frame_diff = (
                (batch_dev.context_obs[:, -1] - batch_dev.target_obs[:, 0])
                .abs()
                .amax(dim=(1, 2, 3))
            )
            mask = valid_0 & is_toggle & (frame_diff <= static_diff_threshold)
            if not bool(mask.any().item()):
                continue
            pred_0, tgt_0 = _forward_1step_latents(
                model, batch_dev, mode=mode, eval_seed=eval_seed
            )
            losses = _pairwise_latent_huber(
                pred_0[mask],
                tgt_0[mask],
                normalize_features=normalize_features,
                huber_delta=huber_delta,
            )
            total_loss += float(losses.sum().item())
            total_count += int(mask.sum().item())
    finally:
        model.train(was_training)

    if total_count == 0:
        return {
            "static_toggle_h1": float("nan"),
            "static_toggle_count": 0.0,
            "static_toggle_available": 0.0,
        }
    return {
        "static_toggle_h1": total_loss / float(total_count),
        "static_toggle_count": float(total_count),
        "static_toggle_available": 1.0,
    }


@torch.no_grad()
def evaluate_counterfactual_ranking(
    model: WorldModel | MemoryAugmentedWorldModel,
    eval_sampler: Any,
    *,
    anchor_step_by_episode: Mapping[EpisodeKey, int] | None = None,
    starting_state_id_by_episode: Mapping[EpisodeKey, str] | None = None,
    batch_size: int = 32,
    eval_seed: int = 0,
    normalize_features: bool = True,
    huber_delta: float = 1.0,
    mode: str = "normal",
    min_outcome_diff: float = 1e-6,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Compute genuine counterfactual action-outcome top-1 ranking accuracy at anchor steps only (R3)."""
    dev = canonical_device(device)
    sampler_anchors = getattr(eval_sampler, "anchor_step_by_episode", None)
    eff_anchors: Mapping[EpisodeKey, int] | None = (
        anchor_step_by_episode
        if anchor_step_by_episode is not None
        else (sampler_anchors if isinstance(sampler_anchors, Mapping) else None)
    )
    sampler_sids = getattr(eval_sampler, "starting_state_id_by_episode", None)
    eff_sids: Mapping[EpisodeKey, str] | None = (
        starting_state_id_by_episode
        if starting_state_id_by_episode is not None
        else (sampler_sids if isinstance(sampler_sids, Mapping) else None)
    )

    was_training = model.training
    model.eval()
    grouped: dict[
        str,
        dict[
            int,
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ],
        ],
    ] = {}
    try:
        for batch in eval_sampler.iter_batches(batch_size, shuffle=False):
            batch_dev = batch.to(dev)
            pred_0, tgt_0 = _forward_1step_latents(
                model, batch_dev, mode=mode, eval_seed=eval_seed
            )
            valid_cpu = batch_dev.valid_mask[:, 0].detach().cpu().tolist()
            actions_cpu = batch_dev.rollout_actions[:, 0].detach().cpu().tolist()
            step_0_cpu = batch_dev.step_ids[:, 0].detach().cpu().tolist()
            ep_keys = getattr(batch_dev, "episode_keys", None)
            start_ids = getattr(batch_dev, "starting_state_ids", None)
            batch_anchors = getattr(batch_dev, "counterfactual_anchor_steps", None)

            for i, is_valid in enumerate(valid_cpu):
                if not is_valid:
                    continue
                ep_key = ep_keys[i] if ep_keys is not None else None
                anchor_step: int | None = None
                if batch_anchors is not None:
                    anchor_step = batch_anchors[i]
                elif eff_anchors is not None and ep_key is not None:
                    anchor_step = eff_anchors.get(ep_key)

                # Never fall back to non-anchor transitions when anchor metadata is absent.
                if anchor_step is None:
                    continue
                if int(step_0_cpu[i]) != int(anchor_step):
                    continue

                s_id: str | None = None
                if start_ids is not None:
                    s_id = start_ids[i]
                elif eff_sids is not None and ep_key is not None:
                    s_id = eff_sids.get(ep_key)
                if s_id is None:
                    continue

                act = int(actions_cpu[i])
                state_map = grouped.setdefault(s_id, {})
                if act in state_map:
                    raise ValueError(
                        f"Duplicate intervention-anchor branch for starting_state_id={s_id!r}, action={act}"
                    )
                state_map[act] = (
                    pred_0[i].detach().cpu(),
                    tgt_0[i].detach().cpu(),
                    batch_dev.target_obs[i, 0].detach().cpu(),
                    batch_dev.context_obs[i].detach().cpu(),
                    batch_dev.context_mask[i].detach().cpu(),
                    batch_dev.context_actions[i].detach().cpu(),
                )
    finally:
        model.train(was_training)

    correct = 0
    probes = 0
    chance_sum = 0.0
    for s_id in sorted(grouped.keys()):
        actions_map = grouped[s_id]
        if len(actions_map) < 2:
            continue
        act_keys = sorted(actions_map.keys())

        # Verify all candidate branches share the exact same starting observation/context.
        ref_ctx_obs = actions_map[act_keys[0]][3]
        ref_ctx_mask = actions_map[act_keys[0]][4]
        ref_ctx_act = actions_map[act_keys[0]][5]
        valid_ctx_act = (
            ref_ctx_mask[:-1] & ref_ctx_mask[1:]
            if ref_ctx_act.numel() > 0
            else None
        )
        for a in act_keys[1:]:
            _, _, _, ctx_obs_a, ctx_mask_a, ctx_act_a = actions_map[a]
            if not torch.equal(ctx_mask_a, ref_ctx_mask):
                raise ValueError(
                    f"Inconsistent starting context_mask across counterfactual branches for starting_state_id={s_id!r}"
                )
            if not torch.equal(ctx_obs_a[ctx_mask_a], ref_ctx_obs[ref_ctx_mask]):
                raise ValueError(
                    f"Inconsistent starting context_obs across counterfactual branches for starting_state_id={s_id!r}"
                )
            if valid_ctx_act is not None and bool(valid_ctx_act.any().item()):
                if not torch.equal(ctx_act_a[valid_ctx_act], ref_ctx_act[valid_ctx_act]):
                    raise ValueError(
                        f"Inconsistent starting context_actions across counterfactual branches for starting_state_id={s_id!r}"
                    )

        obs_stack = torch.stack([actions_map[a][2] for a in act_keys], dim=0)
        # Check if at least two actions produce genuinely distinct outcome frames.
        max_pair_diff = 0.0
        for i in range(len(act_keys)):
            for j in range(i + 1, len(act_keys)):
                diff = float((obs_stack[i] - obs_stack[j]).abs().max().item())
                if diff > max_pair_diff:
                    max_pair_diff = diff
        if max_pair_diff <= min_outcome_diff:
            continue

        tgt_stack = torch.stack([actions_map[a][1] for a in act_keys], dim=0)
        n_cands = len(act_keys)
        for idx_a, a in enumerate(act_keys):
            pred_a = actions_map[a][0].unsqueeze(0).expand_as(tgt_stack)
            dists = _pairwise_latent_huber(
                pred_a,
                tgt_stack,
                normalize_features=normalize_features,
                huber_delta=huber_delta,
            )
            best_idx = int(torch.argmin(dists).item())
            if best_idx == idx_a:
                correct += 1
            probes += 1
            chance_sum += 1.0 / float(n_cands)

    if probes == 0:
        return {
            "distinct_outcome_top1": float("nan"),
            "distinct_outcome_probes": 0.0,
            "distinct_outcome_chance": float("nan"),
            "distinct_outcome_available": 0.0,
        }
    return {
        "distinct_outcome_top1": float(correct) / float(probes),
        "distinct_outcome_probes": float(probes),
        "distinct_outcome_chance": chance_sum / float(probes),
        "distinct_outcome_available": 1.0,
    }
