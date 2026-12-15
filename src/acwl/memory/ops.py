"""Numerically safe attention primitives and shared validation helpers for ACWL memory."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

EpisodeKey = tuple[str, str, int]


def canonical_device(device: torch.device | str) -> torch.device:
    """Normalize a device specifier so ``'mps'`` and ``'mps:0'`` compare equal."""
    dev = torch.device(device)
    if dev.type in ("mps", "cuda") and dev.index is None:
        return torch.device(dev.type, 0)
    return dev


def accum_dtype(device: torch.device | str) -> torch.dtype:
    """Return float32 on Apple MPS (which lacks float64 support) and float64 elsewhere."""
    return torch.float32 if torch.device(device).type == "mps" else torch.float64


def validate_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate an integer value, rejecting booleans and out-of-range bounds."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    ival = int(value)
    if min_value is not None and ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {ival}")
    if max_value is not None and ival > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {ival}")
    return ival


def validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
    upper_open: bool = False,
) -> float:
    """Validate a finite real float scalar, rejecting bools, complex numbers, and NaN/Inf."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__}")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real finite float, got {type(value).__name__}")
    if not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {fval}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    if max_value is not None:
        if upper_open and fval >= max_value:
            raise ValueError(f"{name} must be < {max_value}, got {fval}")
        if not upper_open and fval > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {fval}")
    return fval


def validate_non_empty_str(value: Any, name: str) -> str:
    """Validate that a field is a non-empty string."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def validate_optional_non_empty_str(value: Any, name: str) -> str | None:
    """Validate an optional string that must be non-empty when not None."""
    if value is None:
        return None
    return validate_non_empty_str(value, name)


def validate_episode_key(value: Any, name: str = "episode_key") -> EpisodeKey:
    """Validate canonical ``(env_id, run_id, episode_id)`` key tuple."""
    if not isinstance(value, tuple) or len(value) != 3:
        raise TypeError(
            f"{name} must be a 3-tuple (env_id, run_id, episode_id), got {type(value).__name__}"
        )
    env_id = validate_non_empty_str(value[0], f"{name}[0]")
    run_id = validate_non_empty_str(value[1], f"{name}[1]")
    episode_id = validate_int(value[2], f"{name}[2]", min_value=0)
    return (env_id, run_id, episode_id)


def safe_masked_softmax(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    dim: int = -1,
    validate_finite: bool = True,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute softmax strictly over ``valid_mask == True`` slots, returning exact zeros on all-False rows.

    Safely avoids ``-inf`` inside ``exp()`` and ``0/0`` division in forward and backward passes
    across CPU and Apple MPS in ``torch.float32`` without ``torch.float64``.
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}")
    if not isinstance(valid_mask, torch.Tensor):
        raise TypeError(f"valid_mask must be a torch.Tensor, got {type(valid_mask).__name__}")
    if not logits.is_floating_point():
        raise TypeError(f"logits must have floating-point dtype, got {logits.dtype}")
    if valid_mask.dtype != torch.bool:
        raise TypeError(f"valid_mask must have dtype torch.bool, got {valid_mask.dtype}")
    if valid_mask.shape != logits.shape:
        raise ValueError(
            f"valid_mask shape {tuple(valid_mask.shape)} must match logits shape {tuple(logits.shape)}"
        )
    if valid_mask.device != logits.device:
        raise ValueError(
            f"valid_mask device ({valid_mask.device}) must match logits device ({logits.device})"
        )
    if logits.ndim == 0:
        raise ValueError("logits must have at least 1 dimension")
    if not isinstance(validate_finite, bool):
        raise TypeError(
            f"validate_finite must be a bool, got {type(validate_finite).__name__}"
        )
    dim_val = validate_int(dim, "dim")
    eps_val = validate_finite_float(eps, "eps", strictly_positive=True)

    norm_dim = dim_val if dim_val >= 0 else logits.ndim + dim_val
    if norm_dim < 0 or norm_dim >= logits.ndim:
        raise ValueError(f"dim={dim_val} out of range for tensor rank {logits.ndim}")

    # Empty store / zero-candidate fast path avoids RuntimeError in .max(dim=...).
    if logits.shape[norm_dim] == 0:
        return logits * 0.0

    if validate_finite and bool(valid_mask.any().item()):
        if not bool(torch.isfinite(logits[valid_mask]).all().item()):
            raise ValueError("logits contain NaN or Inf at valid_mask == True positions")

    dtype_min = torch.finfo(logits.dtype).min
    has_valid = valid_mask.any(dim=norm_dim, keepdim=True)

    # 1. Dtype-appropriate finite floor strictly for row-max reduction.
    floor_tensor = logits.new_full((), dtype_min)
    masked_for_max = torch.where(valid_mask, logits, floor_tensor)
    row_max = masked_for_max.max(dim=norm_dim, keepdim=True).values
    max_val = torch.where(has_valid, row_max, torch.zeros_like(row_max))

    # 2. Pre-zero invalid logits BEFORE subtraction so invalid -inf/NaN never enter arithmetic or grads.
    clean_logits = torch.where(valid_mask, logits, logits.new_zeros(()))
    shifted = torch.where(valid_mask, clean_logits - max_val.detach(), logits.new_zeros(()))

    # Every valid row has at least one shifted == 0 -> exp(0) == 1.0 -> denom >= 1.0;
    # all-invalid rows have exp_vals == 0 and denom clamped to eps, then explicitly zero-replaced.
    exp_vals = torch.exp(shifted) * valid_mask.to(dtype=logits.dtype)
    denom = exp_vals.sum(dim=norm_dim, keepdim=True).clamp_min(eps_val)
    probs = exp_vals / denom
    return torch.where(has_valid, probs, logits.new_zeros(()))
