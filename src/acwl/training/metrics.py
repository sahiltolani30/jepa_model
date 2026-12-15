"""Latent collapse diagnostics, finiteness guards, and training exceptions."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn


class NonFiniteTrainingError(RuntimeError):
    """Raised when loss or parameter gradients become NaN or Inf."""


class InvalidBatchError(ValueError):
    """Raised when a training or evaluation batch violates shape/dtype/mask contracts."""


@dataclass(frozen=True)
class CollapseAlert:
    """Structured alert describing a potential representation collapse signal."""

    metric: str
    value: float
    threshold: float
    message: str


def compute_latent_diagnostics(
    z_context: torch.Tensor,
    pred_latents: torch.Tensor,
    target_latents: torch.Tensor,
    valid_mask: torch.Tensor,
) -> dict[str, float]:
    """Compute anti-collapse and scale diagnostics from online, predicted, and target latents."""
    if not isinstance(z_context, torch.Tensor) or z_context.ndim != 3:
        raise ValueError("z_context must be a 3D tensor [B, N, D]")
    if not isinstance(pred_latents, torch.Tensor) or pred_latents.ndim != 4:
        raise ValueError("pred_latents must be a 4D tensor [B, H, N, D]")
    if not isinstance(target_latents, torch.Tensor) or target_latents.shape != pred_latents.shape:
        raise ValueError("target_latents must match pred_latents shape [B, H, N, D]")
    if (
        not isinstance(valid_mask, torch.Tensor)
        or valid_mask.dtype != torch.bool
        or valid_mask.shape != pred_latents.shape[:2]
    ):
        raise ValueError("valid_mask must be a bool tensor of shape [B, H]")

    with torch.no_grad():
        z_ctx = z_context.detach().to(dtype=torch.float32)
        pred = pred_latents.detach().to(dtype=torch.float32)
        target = target_latents.detach().to(dtype=torch.float32)

        bsz, _, _, feat_dim = pred.shape
        g_online = z_ctx.mean(dim=1)  # [B, D]
        latent_mean = float(g_online.mean().item())

        if bsz >= 2:
            per_dim_var = g_online.var(dim=0, unbiased=False)
            per_dim_std = torch.sqrt(torch.clamp(per_dim_var, min=0.0))
            latent_std_min = float(per_dim_std.min().item())
            latent_std_mean = float(per_dim_std.mean().item())
            latent_var_mean = float(per_dim_var.mean().item())
            near_zero_std_frac = float((per_dim_std < 1e-4).to(dtype=torch.float32).mean().item())
            cross_obs_var = float(z_ctx.var(dim=0, unbiased=False).mean().item())

            g_centered = g_online - g_online.mean(dim=0, keepdim=True)
            if feat_dim > 1:
                cov = (g_centered.T @ g_centered) / float(bsz - 1)
                off_diag_mask = ~torch.eye(feat_dim, dtype=torch.bool, device=cov.device)
                off_diag_cov_mean = float(cov[off_diag_mask].abs().mean().item())
            else:
                off_diag_cov_mean = 0.0

            svals = torch.linalg.svdvals(g_centered)
            s_sum = float(svals.sum().item())
            if s_sum > 0.0:
                probs = svals / s_sum
                probs = probs[probs > 0.0]
                entropy = -torch.sum(probs * torch.log(probs))
                effective_rank = float(torch.exp(entropy).item())
            else:
                effective_rank = 0.0
        else:
            latent_std_min = 0.0
            latent_std_mean = 0.0
            latent_var_mean = 0.0
            near_zero_std_frac = 1.0
            off_diag_cov_mean = 0.0
            effective_rank = 0.0
            cross_obs_var = 0.0

        num_valid = int(valid_mask.sum().item())
        if num_valid > 0:
            pred_norms = torch.linalg.vector_norm(pred, dim=-1)  # [B, H, N]
            target_norms = torch.linalg.vector_norm(target, dim=-1)  # [B, H, N]
            mask_expanded = valid_mask.unsqueeze(-1).expand_as(pred_norms)
            pred_norm_mean = float(pred_norms[mask_expanded].mean().item())
            target_norm_mean = float(target_norms[mask_expanded].mean().item())
        else:
            pred_norm_mean = 0.0
            target_norm_mean = 0.0

    return {
        "latent_mean": latent_mean,
        "latent_std_min": latent_std_min,
        "latent_std_mean": latent_std_mean,
        "latent_var_mean": latent_var_mean,
        "near_zero_std_frac": near_zero_std_frac,
        "off_diag_cov_mean": off_diag_cov_mean,
        "effective_rank": effective_rank,
        "pred_norm_mean": pred_norm_mean,
        "target_norm_mean": target_norm_mean,
        "cross_obs_var": cross_obs_var,
        "num_valid_steps": float(num_valid),
    }


def _accum_dtype(device: torch.device | str) -> torch.dtype:
    """Return float32 on MPS (which lacks float64 support) and float64 elsewhere."""
    return torch.float32 if torch.device(device).type == "mps" else torch.float64


def check_finite_loss_and_grads(loss: torch.Tensor, module: nn.Module) -> float:
    """Verify loss and all non-None parameter gradients are finite; return global L2 grad norm."""
    if not isinstance(loss, torch.Tensor):
        raise TypeError(f"loss must be a torch.Tensor, got {type(loss).__name__}")
    if not bool(torch.isfinite(loss).all().item()):
        raise NonFiniteTrainingError(f"Non-finite loss detected: {loss.detach().tolist()}")

    sq_norm = 0.0
    for name, param in module.named_parameters():
        if param.grad is None:
            continue
        grad = param.grad.detach()
        if not bool(torch.isfinite(grad).all().item()):
            raise NonFiniteTrainingError(f"Non-finite gradient detected in parameter '{name}'")
        g_acc = grad.to(dtype=_accum_dtype(grad.device))
        sq_norm += float(torch.sum(g_acc * g_acc).item())

    grad_norm = math.sqrt(sq_norm)
    if not math.isfinite(grad_norm):
        raise NonFiniteTrainingError(f"Non-finite global gradient norm: {grad_norm}")
    return grad_norm


def detect_collapse(
    diagnostics: Mapping[str, float],
    *,
    min_std_threshold: float = 1e-4,
    min_effective_rank: float = 1.5,
    max_near_zero_frac: float = 0.5,
) -> list[str]:
    """Inspect latent diagnostics and return warning messages for collapse indicators."""
    warnings: list[str] = []

    std_min = diagnostics.get("latent_std_min")
    if std_min is not None and std_min < min_std_threshold:
        warnings.append(
            f"latent_std_min={std_min:.3e} < {min_std_threshold:.3e} (dimension collapse risk)"
        )

    std_mean = diagnostics.get("latent_std_mean")
    if std_mean is not None and std_mean < min_std_threshold:
        warnings.append(
            f"latent_std_mean={std_mean:.3e} < {min_std_threshold:.3e} (representation collapse)"
        )

    near_zero_frac = diagnostics.get("near_zero_std_frac")
    if near_zero_frac is not None and near_zero_frac >= max_near_zero_frac:
        warnings.append(
            f"near_zero_std_frac={near_zero_frac:.3f} >= {max_near_zero_frac:.3f}"
        )

    eff_rank = diagnostics.get("effective_rank")
    if eff_rank is not None and eff_rank <= min_effective_rank:
        warnings.append(
            f"effective_rank={eff_rank:.3f} <= {min_effective_rank:.3f} (low rank collapse)"
        )

    pred_norm = diagnostics.get("pred_norm_mean")
    if pred_norm is not None and pred_norm < min_std_threshold:
        warnings.append(
            f"pred_norm_mean={pred_norm:.3e} < {min_std_threshold:.3e} (norm collapse)"
        )

    target_norm = diagnostics.get("target_norm_mean")
    if target_norm is not None and target_norm < min_std_threshold:
        warnings.append(
            f"target_norm_mean={target_norm:.3e} < {min_std_threshold:.3e} (target norm collapse)"
        )

    return warnings
