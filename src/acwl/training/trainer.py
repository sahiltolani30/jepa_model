"""M2 world-model training loop, validation evaluator, and JSONL metrics logging."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn as nn

from acwl.seeding import seed_everything
from acwl.training.checkpoint import load_checkpoint, save_checkpoint
from acwl.training.dataset import M2SequenceBatch, ReplaySequenceSampler
from acwl.training.ema import _validate_decay, update_ema
from acwl.training.losses import (
    _validate_finite_float,
    compute_horizon_weights,
    compute_world_model_loss,
)
from acwl.training.metrics import (
    InvalidBatchError,
    check_finite_loss_and_grads,
    compute_latent_diagnostics,
    detect_collapse,
)


@runtime_checkable
class WorldModelOutputProtocol(Protocol):
    """Runtime protocol matching ``acwl.models.world_model.WorldModelOutput``."""

    z_context: torch.Tensor
    pred_latents: torch.Tensor
    target_latents: torch.Tensor | None
    action_embeds: torch.Tensor


@runtime_checkable
class WorldModelProtocol(Protocol):
    """Runtime protocol matching ``acwl.models.world_model.WorldModel``."""

    training: bool

    def train(self, mode: bool = True) -> Any: ...
    def eval(self) -> Any: ...
    def to(self, *args: Any, **kwargs: Any) -> Any: ...
    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state_dict: dict[str, Any], strict: bool = True) -> Any: ...
    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]: ...
    def named_parameters(
        self, prefix: str = "", recurse: bool = True
    ) -> Iterator[tuple[str, nn.Parameter]]: ...
    def buffers(self, recurse: bool = True) -> Iterator[torch.Tensor]: ...
    def __call__(
        self,
        context_obs_hwc: torch.Tensor,
        rollout_actions: torch.Tensor,
        target_obs_hwc: torch.Tensor | None = None,
        context_actions: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> WorldModelOutputProtocol: ...


@dataclass(frozen=True)
class TrainerConfig:
    """Configuration for M2Trainer loss weights, EMA, gradient clipping, and device."""

    horizon_weights: tuple[float, ...] | None = None
    huber_delta: float = 1.0
    normalize_features: bool = True
    one_step_weight: float = 0.5
    variance_gamma: float = 1.0
    lambda_var: float = 0.05
    lambda_cov: float = 0.01
    ema_decay: float = 0.996
    grad_clip_norm: float = 1.0
    device: str = "cpu"


def _validate_non_bool_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {ival}")
    return ival


def _snapshot_optimizer_tensors(optimizer: torch.optim.Optimizer) -> list[torch.Tensor]:
    tensors: list[torch.Tensor] = []
    for state_val in optimizer.state.values():
        if isinstance(state_val, dict):
            for v in state_val.values():
                if isinstance(v, torch.Tensor):
                    tensors.append(v.detach().clone())
    return tensors


class M2Trainer:
    """Trainer and evaluator for the M2 action-conditioned latent world model."""

    def __init__(
        self,
        world_model: WorldModelProtocol,
        *,
        optimizer: torch.optim.Optimizer,
        loss_config: Any | None = None,
        config: TrainerConfig | Any | None = None,
        horizon_weights: Sequence[float] | None = None,
        huber_delta: float = 1.0,
        normalize_features: bool = True,
        one_step_weight: float = 0.5,
        variance_gamma: float = 1.0,
        lambda_var: float = 0.05,
        lambda_cov: float = 0.01,
        ema_decay: float = 0.996,
        grad_clip_norm: float = 1.0,
        device: str | torch.device = "cpu",
        output_dir: str | Path | None = None,
        scheduler: Any | None = None,
    ) -> None:
        cfg_source = config if config is not None else loss_config
        if cfg_source is not None:
            horizon_weights = getattr(cfg_source, "horizon_weights", horizon_weights)
            huber_delta = getattr(cfg_source, "huber_delta", huber_delta)
            normalize_features = getattr(cfg_source, "normalize_features", normalize_features)
            one_step_weight = getattr(cfg_source, "one_step_weight", one_step_weight)
            variance_gamma = getattr(cfg_source, "variance_gamma", variance_gamma)
            lambda_var = getattr(cfg_source, "lambda_var", lambda_var)
            lambda_cov = getattr(cfg_source, "lambda_cov", lambda_cov)
            ema_decay = getattr(cfg_source, "ema_decay", ema_decay)
            grad_clip_norm = getattr(cfg_source, "grad_clip_norm", grad_clip_norm)
            device = getattr(cfg_source, "device", device)

        self.device = torch.device(device)
        self.world_model = world_model
        self.world_model.to(self.device)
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
        self.ema_decay = _validate_decay(ema_decay)
        self.grad_clip_norm = _validate_finite_float(
            grad_clip_norm, "grad_clip_norm", strictly_positive=True
        )

        self.step: int = 0
        self.last_collapse_warnings: list[str] = []

    def _validate_batch(self, batch: Any) -> None:
        if not isinstance(batch, M2SequenceBatch):
            raise InvalidBatchError(
                f"batch must be an M2SequenceBatch, got {type(batch).__name__}"
            )
        if batch.context_obs.shape[0] < 1:
            raise InvalidBatchError("batch size must be >= 1")
        if not bool(batch.context_mask[:, -1].all().item()):
            raise InvalidBatchError(
                "context_mask[:, -1] must be True for all batch items (anchor frame o_t required)"
            )
        if not bool(batch.valid_mask.any().item()):
            raise InvalidBatchError("valid_mask must contain at least one valid transition")

        if batch.context_actions.numel() > 0:
            if bool((batch.context_actions < 0).any().item()):
                raise InvalidBatchError("context_actions must be non-negative")
        if bool((batch.rollout_actions[batch.valid_mask] < 0).any().item()):
            raise InvalidBatchError("rollout_actions on valid positions must be non-negative")

        action_encoder = getattr(self.world_model, "action_encoder", None)
        num_actions = getattr(action_encoder, "num_actions", None)
        if isinstance(num_actions, int) and num_actions > 0:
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

    def _assert_target_eval_and_frozen(self) -> None:
        target_enc = getattr(self.world_model, "target_encoder", None)
        if isinstance(target_enc, nn.Module):
            if target_enc.training:
                raise RuntimeError("world_model.target_encoder must remain in eval() mode")
            for name, param in target_enc.named_parameters():
                if param.requires_grad:
                    raise RuntimeError(
                        f"world_model.target_encoder parameter {name!r} must have requires_grad=False"
                    )

    def _online_parameters(self) -> list[nn.Parameter]:
        online_fn = getattr(self.world_model, "online_parameters", None)
        if callable(online_fn):
            return list(online_fn())
        return [p for p in self.world_model.parameters() if p.requires_grad]

    def _apply_ema_update(self) -> float:
        ema_fn = getattr(self.world_model, "ema_update", None)
        if callable(ema_fn):
            return float(ema_fn(self.ema_decay))
        online_enc = getattr(self.world_model, "online_encoder", None)
        target_enc = getattr(self.world_model, "target_encoder", None)
        if isinstance(online_enc, nn.Module) and isinstance(target_enc, nn.Module):
            return update_ema(online_enc, target_enc, self.ema_decay)
        raise AttributeError(
            "world_model must implement ema_update(decay) or expose online_encoder/target_encoder"
        )

    def train_step(self, batch: M2SequenceBatch) -> dict[str, float]:
        """Run one validated optimization step followed by EMA target update and diagnostics."""
        self._validate_batch(batch)
        batch_dev = batch.to(self.device)

        self.world_model.train(True)
        self._assert_target_eval_and_frozen()

        ctx_actions = (
            batch_dev.context_actions if batch_dev.context_actions.shape[1] > 0 else None
        )
        out = self.world_model(
            context_obs_hwc=batch_dev.context_obs,
            rollout_actions=batch_dev.rollout_actions,
            target_obs_hwc=batch_dev.target_obs,
            context_actions=ctx_actions,
            context_mask=batch_dev.context_mask,
            action_mask=batch_dev.valid_mask,
        )
        if out.target_latents is None:
            raise RuntimeError("world_model.forward must return target_latents when target_obs_hwc is given")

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

        target_enc = getattr(self.world_model, "target_encoder", None)
        if isinstance(target_enc, nn.Module):
            for name, param in target_enc.named_parameters():
                if param.grad is not None:
                    raise RuntimeError(
                        f"Stop-gradient violation: target_encoder.{name} received a gradient"
                    )

        grad_norm = check_finite_loss_and_grads(loss_res.total, self.world_model)  # type: ignore[arg-type]
        online_params = self._online_parameters()
        if online_params:
            torch.nn.utils.clip_grad_norm_(online_params, self.grad_clip_norm)

        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        ema_dist = self._apply_ema_update()

        diagnostics = compute_latent_diagnostics(
            out.z_context, out.pred_latents, out.target_latents, batch_dev.valid_mask
        )
        warnings = detect_collapse(diagnostics)
        self.last_collapse_warnings = warnings
        self.step += 1

        metrics: dict[str, float] = {
            "step": float(self.step),
            "loss": float(loss_res.total.detach().item()),
            "pred_loss": float(loss_res.pred_loss.detach().item()),
            "one_step_loss": float(loss_res.one_step_loss.detach().item()),
            "reg_loss": float(loss_res.reg_total.detach().item()),
            "var_loss": float(loss_res.var_loss.detach().item()),
            "cov_loss": float(loss_res.cov_loss.detach().item()),
            "grad_norm": grad_norm,
            "ema_decay": self.ema_decay,
            "ema_param_dist": ema_dist,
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
        val_sampler: ReplaySequenceSampler,
        *,
        batch_size: int,
        eval_seed: int = 0,
        shuffle_actions: bool = False,
    ) -> dict[str, float]:
        """Evaluate deterministically under ``model.eval()`` and ``torch.no_grad()``."""
        bsz = _validate_non_bool_int(batch_size, "batch_size", min_value=1)
        seed_val = _validate_non_bool_int(eval_seed, "eval_seed", min_value=0)
        if not isinstance(shuffle_actions, bool):
            raise TypeError(
                f"shuffle_actions must be a bool, got {type(shuffle_actions).__name__}"
            )
        if not isinstance(val_sampler, ReplaySequenceSampler):
            raise TypeError(
                f"val_sampler must be a ReplaySequenceSampler, got {type(val_sampler).__name__}"
            )

        was_training = getattr(self.world_model, "training", False)
        pre_params = [p.detach().clone() for p in self.world_model.parameters()]
        pre_buffers = [b.detach().clone() for b in self.world_model.buffers()]
        pre_opt_tensors = _snapshot_optimizer_tensors(self.optimizer)

        shuffle_gen = torch.Generator(device="cpu").manual_seed(seed_val)
        horizon = val_sampler.horizon
        sum_loss_h = [0.0 for _ in range(horizon)]
        sum_counts_h = [0 for _ in range(horizon)]
        num_valid_windows = 0

        z_context_chunks: list[torch.Tensor] = []
        pred_chunks: list[torch.Tensor] = []
        target_chunks: list[torch.Tensor] = []
        mask_chunks: list[torch.Tensor] = []

        self.world_model.eval()
        try:
            with torch.no_grad():
                for batch in val_sampler.iter_batches(bsz, shuffle=False):
                    self._validate_batch(batch)
                    batch_dev = batch.to(self.device)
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
        finally:
            self.world_model.train(was_training)
            target_enc = getattr(self.world_model, "target_encoder", None)
            if isinstance(target_enc, nn.Module):
                target_enc.eval()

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
            "val_collapse_warning_count": float(len(val_warnings)),
        }
        for k_idx, h_val in enumerate(per_horizon_val, start=1):
            result[f"val_loss_h{k_idx}"] = h_val
        result.update(diag)
        return result

    def train(
        self,
        train_sampler: ReplaySequenceSampler,
        val_sampler: ReplaySequenceSampler | None,
        *,
        num_steps: int,
        batch_size: int,
        val_every: int,
        checkpoint_every: int,
        seed: int,
        config_dict: dict[str, Any],
        split_metadata: dict[str, Any],
        resume_from: str | Path | None = None,
    ) -> list[dict[str, float]]:
        """Run the full M2 training loop with periodic validation, checkpointing, and JSONL logs."""
        total_steps = _validate_non_bool_int(num_steps, "num_steps", min_value=0)
        bsz = _validate_non_bool_int(batch_size, "batch_size", min_value=1)
        val_interval = _validate_non_bool_int(val_every, "val_every", min_value=0)
        ckpt_interval = _validate_non_bool_int(checkpoint_every, "checkpoint_every", min_value=0)
        resolved_seed = _validate_non_bool_int(seed, "seed", min_value=0)

        train_rng = np.random.default_rng(resolved_seed + self.step)
        if resume_from is not None:
            ckpt_meta = load_checkpoint(
                resume_from,
                world_model=self.world_model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                map_location=self.device,
                restore_rng=True,
            )
            self.step = int(ckpt_meta["step"])
            extra = ckpt_meta.get("extra")
            if isinstance(extra, dict) and "train_rng_state" in extra:
                train_rng.bit_generator.state = copy.deepcopy(extra["train_rng_state"])
            else:
                train_rng = np.random.default_rng(resolved_seed + self.step)
        else:
            seed_everything(resolved_seed)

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
                    val_sampler, batch_size=bsz, eval_seed=resolved_seed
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
                save_checkpoint(
                    step_ckpt,
                    world_model=self.world_model,
                    optimizer=self.optimizer,
                    step=self.step,
                    config=config_dict,
                    split_metadata=split_metadata,
                    scheduler=self.scheduler,
                    extra={"train_rng_state": train_rng.bit_generator.state},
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
