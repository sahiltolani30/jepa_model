"""Prediction and collapse-regularization loss functions for M2 world-model training."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    ival = int(value)
    if ival < 1:
        raise ValueError(f"{name} must be >= 1, got {ival}")
    return ival


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real float, got {type(value).__name__}")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real float, got {type(value).__name__}")
    if not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real float, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fval}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    return fval


def compute_horizon_weights(
    horizon: int,
    weights: Sequence[float] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute normalized positive horizon weights summing to 1.0.

    When ``weights`` is ``None``, uses ``1 / k`` for ``k = 1, ..., horizon`` normalized to sum 1.
    When ``weights`` is provided, validates exact length ``horizon``, finite non-negative entries,
    and positive sum before normalizing to sum 1.
    """
    h = _validate_positive_int(horizon, "horizon")
    if weights is None:
        raw = torch.tensor([1.0 / float(k) for k in range(1, h + 1)], dtype=torch.float32)
        return raw / raw.sum()

    if isinstance(weights, (str, bytes, bytearray)):
        raise TypeError(f"weights must be a numeric sequence or Tensor, got {type(weights).__name__}")

    if isinstance(weights, torch.Tensor):
        if weights.ndim != 1 or weights.shape[0] != h:
            raise ValueError(
                f"weights tensor must have shape [{h}], got {tuple(weights.shape)}"
            )
        if weights.dtype == torch.bool or weights.is_complex():
            raise TypeError(f"weights tensor must be real numeric, got {weights.dtype}")
        raw = weights.detach().to(dtype=torch.float32, device="cpu")
        if not torch.isfinite(raw).all():
            raise ValueError("weights tensor must contain only finite values")
        if (raw < 0.0).any():
            raise ValueError("weights tensor must be non-negative")
        total = float(raw.sum().item())
        if total <= 0.0:
            raise ValueError("weights sum must be strictly positive")
        return raw / raw.sum()

    if not isinstance(weights, Sequence) and not isinstance(weights, np.ndarray):
        raise TypeError(
            f"weights must be a sequence of floats or Tensor, got {type(weights).__name__}"
        )

    values: list[float] = []
    for idx, item in enumerate(weights):
        values.append(
            _validate_finite_float(item, f"weights[{idx}]", min_value=0.0)
        )
    if len(values) != h:
        raise ValueError(f"weights length ({len(values)}) must equal horizon ({h})")
    raw = torch.tensor(values, dtype=torch.float32)
    total = float(raw.sum().item())
    if total <= 0.0:
        raise ValueError("weights sum must be strictly positive")
    return raw / raw.sum()


@dataclass(frozen=True)
class PredictionLossResult:
    """Outputs of masked multi-step Huber latent prediction loss."""

    total: torch.Tensor
    one_step_loss: torch.Tensor
    per_horizon: tuple[float, ...]
    valid_counts: tuple[int, ...]


@dataclass(frozen=True)
class RegLossResult:
    """Outputs of VICReg-style online collapse regularization."""

    total: torch.Tensor
    var_loss: torch.Tensor
    cov_loss: torch.Tensor


@dataclass(frozen=True)
class WorldModelLossResult:
    """Combined world-model training loss and scalar breakdowns."""

    total: torch.Tensor
    pred_loss: torch.Tensor
    one_step_loss: torch.Tensor
    reg_total: torch.Tensor
    var_loss: torch.Tensor
    cov_loss: torch.Tensor
    per_horizon: tuple[float, ...]
    valid_counts: tuple[int, ...]


def masked_huber_prediction_loss(
    pred_latents: torch.Tensor,
    target_latents: torch.Tensor,
    valid_mask: torch.Tensor,
    horizon_weights: torch.Tensor | Sequence[float] | None,
    *,
    delta: float = 1.0,
    normalize_features: bool = True,
) -> PredictionLossResult:
    """Compute horizon-weighted masked smooth-L1 / Huber latent prediction loss.

    Steps implemented:
    1. Defensively detaches ``target_latents`` (stop-gradient ``sg``).
    2. When ``normalize_features=True``, applies functional ``F.layer_norm`` over the
       last dimension ``D`` independently to ``pred_latents`` and detached ``target_latents``.
    3. Computes elementwise Huber / smooth-L1 loss via
       ``F.smooth_l1_loss(pred, target, reduction="none", beta=delta)`` over ``[B, H, N, D]``.
    4. Averages over latent dimension ``D`` and spatial tokens ``N`` to obtain per-``(b, h)``
       losses of shape ``[B, H]``.
    5. Computes the masked mean over batch items per horizon step ``h`` where
       ``valid_counts[h] > 0``.
    6. Computes the horizon-weighted sum over active horizons (``valid_counts[h] > 0``)
       normalized by the sum of active horizon weights.
    """
    if not isinstance(pred_latents, torch.Tensor) or not isinstance(target_latents, torch.Tensor):
        raise TypeError("pred_latents and target_latents must be torch.Tensor")
    if pred_latents.ndim != 4:
        raise ValueError(
            f"pred_latents must have shape [B, H, N, D], got {tuple(pred_latents.shape)}"
        )
    if target_latents.shape != pred_latents.shape:
        raise ValueError(
            f"target_latents shape {tuple(target_latents.shape)} must match "
            f"pred_latents shape {tuple(pred_latents.shape)}"
        )
    if not pred_latents.is_floating_point() or not target_latents.is_floating_point():
        raise ValueError("pred_latents and target_latents must have floating-point dtypes")

    if not isinstance(valid_mask, torch.Tensor):
        raise ValueError(f"valid_mask must be a torch.Tensor, got {type(valid_mask).__name__}")
    if valid_mask.dtype != torch.bool:
        raise ValueError(f"valid_mask must have dtype torch.bool, got {valid_mask.dtype}")
    bsz, horizon, n_tokens, feat_dim = pred_latents.shape
    if valid_mask.shape != (bsz, horizon):
        raise ValueError(
            f"valid_mask must have shape {(bsz, horizon)}, got {tuple(valid_mask.shape)}"
        )
    if n_tokens < 1 or feat_dim < 1:
        raise ValueError(
            f"pred_latents must have positive N and D, got {tuple(pred_latents.shape)}"
        )
    if not bool(valid_mask.any().item()):
        raise ValueError("valid_mask has zero valid elements in batch")

    beta = _validate_finite_float(delta, "delta", strictly_positive=True)
    if not isinstance(normalize_features, bool):
        raise TypeError(
            f"normalize_features must be a bool, got {type(normalize_features).__name__}"
        )

    weights_cpu = compute_horizon_weights(horizon, horizon_weights)
    weights = weights_cpu.to(device=pred_latents.device, dtype=pred_latents.dtype)

    target = target_latents.detach()
    pred = pred_latents
    if normalize_features:
        pred = F.layer_norm(pred, (feat_dim,))
        target = F.layer_norm(target, (feat_dim,))

    elem_loss = F.smooth_l1_loss(pred, target, reduction="none", beta=beta)
    per_bh = elem_loss.mean(dim=(-2, -1))  # [B, H]

    valid_counts: list[int] = []
    per_horizon_tensors: list[torch.Tensor] = []
    per_horizon_floats: list[float] = []
    active_weights_sum = pred_latents.new_zeros(())
    weighted_sum = pred_latents.new_zeros(())

    zero_bh = torch.zeros_like(per_bh[:, 0])
    for h in range(horizon):
        mask_h = valid_mask[:, h]
        count_h = int(mask_h.sum().item())
        valid_counts.append(count_h)
        if count_h > 0:
            masked_vals = torch.where(mask_h, per_bh[:, h], zero_bh)
            loss_h = masked_vals.sum() / float(count_h)
            per_horizon_tensors.append(loss_h)
            per_horizon_floats.append(float(loss_h.detach().item()))
            weighted_sum = weighted_sum + weights[h] * loss_h
            active_weights_sum = active_weights_sum + weights[h]
        else:
            per_horizon_tensors.append(pred_latents.new_zeros(()))
            per_horizon_floats.append(0.0)

    if float(active_weights_sum.detach().item()) <= 0.0:
        raise ValueError("Active horizon weights sum must be strictly positive")

    total = weighted_sum / active_weights_sum
    one_step_loss = (
        per_horizon_tensors[0] if valid_counts[0] > 0 else pred_latents.new_zeros(())
    )

    return PredictionLossResult(
        total=total,
        one_step_loss=one_step_loss,
        per_horizon=tuple(per_horizon_floats),
        valid_counts=tuple(valid_counts),
    )


def vicreg_collapse_regularizer(
    z_context: torch.Tensor,
    *,
    gamma: float = 1.0,
    lambda_var: float = 0.05,
    lambda_cov: float = 0.01,
    eps: float = 1e-4,
) -> RegLossResult:
    """Compute VICReg variance/covariance regularizer on pooled online context latents.

    Strictly operates on ``g_online = z_context.mean(dim=1)`` of shape ``[B, D]`` with
    gradients preserved (``docs/02_MATHEMATICAL_SPEC.md`` §4). Returns finite zero tensors
    when ``B < 2`` or when both ``lambda_var`` and ``lambda_cov`` are zero.
    """
    if not isinstance(z_context, torch.Tensor):
        raise TypeError(f"z_context must be a torch.Tensor, got {type(z_context).__name__}")
    if z_context.ndim != 3:
        raise ValueError(
            f"z_context must have shape [B, N, D], got {tuple(z_context.shape)}"
        )
    if not z_context.is_floating_point():
        raise ValueError(f"z_context must have floating dtype, got {z_context.dtype}")
    bsz, n_tokens, feat_dim = z_context.shape
    if n_tokens < 1 or feat_dim < 1:
        raise ValueError(f"z_context must have positive N and D, got {tuple(z_context.shape)}")

    gamma_val = _validate_finite_float(gamma, "gamma", strictly_positive=True)
    l_var_w = _validate_finite_float(lambda_var, "lambda_var", min_value=0.0)
    l_cov_w = _validate_finite_float(lambda_cov, "lambda_cov", min_value=0.0)
    eps_val = _validate_finite_float(eps, "eps", strictly_positive=True)

    g_online = z_context.mean(dim=1)  # [B, D], preserves gradients

    if bsz < 2 or (l_var_w == 0.0 and l_cov_w == 0.0):
        zero = g_online.new_zeros(())
        return RegLossResult(total=zero, var_loss=zero, cov_loss=zero)

    var = g_online.var(dim=0, unbiased=False)
    std = torch.sqrt(var + eps_val)
    var_loss = torch.mean(F.relu(gamma_val - std) ** 2)

    if feat_dim > 1:
        g_centered = g_online - g_online.mean(dim=0, keepdim=True)
        cov = (g_centered.T @ g_centered) / float(bsz - 1)
        off_diag_mask = ~torch.eye(feat_dim, dtype=torch.bool, device=cov.device)
        cov_off = cov[off_diag_mask]
        cov_loss = (cov_off * cov_off).sum() / float(feat_dim)
    else:
        cov_loss = g_online.new_zeros(())

    total = l_var_w * var_loss + l_cov_w * cov_loss
    return RegLossResult(total=total, var_loss=var_loss, cov_loss=cov_loss)


def compute_world_model_loss(
    z_context: torch.Tensor,
    pred_latents: torch.Tensor,
    target_latents: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    horizon_weights: torch.Tensor | Sequence[float] | None = None,
    delta: float = 1.0,
    normalize_features: bool = True,
    one_step_weight: float = 0.5,
    one_step_pred_latents: torch.Tensor | None = None,
    gamma: float = 1.0,
    lambda_var: float = 0.05,
    lambda_cov: float = 0.01,
) -> WorldModelLossResult:
    """Compute total M2 world-model loss: ``L_pred + one_step_weight * L_1step + L_repr_reg``."""
    w_one_step = _validate_finite_float(one_step_weight, "one_step_weight", min_value=0.0)
    pred_res = masked_huber_prediction_loss(
        pred_latents,
        target_latents,
        valid_mask,
        horizon_weights,
        delta=delta,
        normalize_features=normalize_features,
    )

    if one_step_pred_latents is not None:
        if not isinstance(one_step_pred_latents, torch.Tensor):
            raise TypeError("one_step_pred_latents must be a torch.Tensor")
        if one_step_pred_latents.ndim != 3:
            raise ValueError(
                f"one_step_pred_latents must have shape [B, N, D], got {tuple(one_step_pred_latents.shape)}"
            )
        if bool(valid_mask[:, 0].any().item()):
            one_step_res = masked_huber_prediction_loss(
                one_step_pred_latents.unsqueeze(1),
                target_latents[:, :1],
                valid_mask[:, :1],
                [1.0],
                delta=delta,
                normalize_features=normalize_features,
            )
            one_step_loss = one_step_res.one_step_loss
        else:
            one_step_loss = pred_latents.new_zeros(())
    else:
        one_step_loss = pred_res.one_step_loss

    reg_res = vicreg_collapse_regularizer(
        z_context,
        gamma=gamma,
        lambda_var=lambda_var,
        lambda_cov=lambda_cov,
    )
    total = pred_res.total + w_one_step * one_step_loss + reg_res.total

    return WorldModelLossResult(
        total=total,
        pred_loss=pred_res.total,
        one_step_loss=one_step_loss,
        reg_total=reg_res.total,
        var_loss=reg_res.var_loss,
        cov_loss=reg_res.cov_loss,
        per_horizon=pred_res.per_horizon,
        valid_counts=pred_res.valid_counts,
    )
