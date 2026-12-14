"""Exponential moving average (EMA) target-network synchronization and updates."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def _validate_decay(decay: Any) -> float:
    """Validate that EMA decay is a real finite scalar in [0.0, 1.0]."""
    if isinstance(decay, (bool, np.bool_)):
        raise TypeError(f"decay must be a float in [0.0, 1.0], got {type(decay).__name__}")
    if isinstance(decay, (complex, np.complexfloating)):
        raise TypeError(f"decay must be a real float in [0.0, 1.0], got {type(decay).__name__}")
    if not isinstance(decay, (int, float, np.number)):
        raise TypeError(f"decay must be a float in [0.0, 1.0], got {type(decay).__name__}")
    val = float(decay)
    if not math.isfinite(val):
        raise ValueError(f"decay must be finite, got {decay!r}")
    if val < 0.0 or val > 1.0:
        raise ValueError(f"decay must be in [0.0, 1.0], got {val}")
    return val


def _validate_matching_modules(online: nn.Module, target: nn.Module) -> None:
    """Verify online and target modules exist and share identical parameter/buffer layouts."""
    if not isinstance(online, nn.Module):
        raise TypeError(f"online must be an nn.Module, got {type(online).__name__}")
    if not isinstance(target, nn.Module):
        raise TypeError(f"target must be an nn.Module, got {type(target).__name__}")

    online_params = list(online.named_parameters())
    target_params = list(target.named_parameters())
    if len(online_params) != len(target_params):
        raise ValueError(
            f"Parameter count mismatch between online ({len(online_params)}) "
            f"and target ({len(target_params)})"
        )
    for (o_name, o_param), (t_name, t_param) in zip(online_params, target_params, strict=True):
        if o_name != t_name:
            raise ValueError(f"Parameter name mismatch: online={o_name!r}, target={t_name!r}")
        if o_param.shape != t_param.shape:
            raise ValueError(
                f"Parameter shape mismatch for {o_name!r}: "
                f"online={tuple(o_param.shape)}, target={tuple(t_param.shape)}"
            )

    online_buffers = list(online.named_buffers())
    target_buffers = list(target.named_buffers())
    if len(online_buffers) != len(target_buffers):
        raise ValueError(
            f"Buffer count mismatch between online ({len(online_buffers)}) "
            f"and target ({len(target_buffers)})"
        )
    for (o_name, o_buf), (t_name, t_buf) in zip(online_buffers, target_buffers, strict=True):
        if o_name != t_name:
            raise ValueError(f"Buffer name mismatch: online={o_name!r}, target={t_name!r}")
        if o_buf.shape != t_buf.shape:
            raise ValueError(
                f"Buffer shape mismatch for {o_name!r}: "
                f"online={tuple(o_buf.shape)}, target={tuple(t_buf.shape)}"
            )


def _accum_dtype(device: torch.device | str) -> torch.dtype:
    """Return float32 on MPS (which lacks float64 support) and float64 elsewhere."""
    return torch.float32 if torch.device(device).type == "mps" else torch.float64


def ema_parameter_distance(online: nn.Module, target: nn.Module) -> float:
    """Compute the global L2 distance between online and target parameters."""
    _validate_matching_modules(online, target)
    sq_sum = 0.0
    with torch.no_grad():
        for (_, o_param), (_, t_param) in zip(
            online.named_parameters(), target.named_parameters(), strict=True
        ):
            acc_dtype = _accum_dtype(o_param.device)
            diff = o_param.detach().to(dtype=acc_dtype) - t_param.detach().to(
                device=o_param.device, dtype=acc_dtype
            )
            sq_sum += float(torch.sum(diff * diff).item())
    return math.sqrt(sq_sum)


def sync_target_network(online: nn.Module, target: nn.Module) -> None:
    """Hard-copy parameters and buffers from online to target and freeze target in eval mode."""
    _validate_matching_modules(online, target)
    with torch.no_grad():
        for (_, o_param), (_, t_param) in zip(
            online.named_parameters(), target.named_parameters(), strict=True
        ):
            t_param.copy_(o_param.detach().to(device=t_param.device, dtype=t_param.dtype))
            t_param.requires_grad_(False)
        for (_, o_buf), (_, t_buf) in zip(
            online.named_buffers(), target.named_buffers(), strict=True
        ):
            t_buf.copy_(o_buf.detach().to(device=t_buf.device, dtype=t_buf.dtype))
    target.requires_grad_(False)
    target.eval()


def update_ema(online: nn.Module, target: nn.Module, decay: float) -> float:
    """Update target parameters and floating buffers via EMA and return L2 parameter distance.

    Applies ``target = decay * target + (1 - decay) * online`` under ``torch.no_grad()``
    for floating parameters and floating buffers, copies non-floating buffers directly,
    keeps ``target`` in ``.eval()`` mode with ``requires_grad_(False)``, and returns
    ``ema_parameter_distance(online, target)``.
    """
    tau = _validate_decay(decay)
    _validate_matching_modules(online, target)
    one_minus_tau = 1.0 - tau

    with torch.no_grad():
        for (_, o_param), (_, t_param) in zip(
            online.named_parameters(), target.named_parameters(), strict=True
        ):
            o_cast = o_param.detach().to(device=t_param.device, dtype=t_param.dtype)
            if t_param.is_floating_point():
                t_param.mul_(tau).add_(o_cast, alpha=one_minus_tau)
            else:
                t_param.copy_(o_cast)
            t_param.requires_grad_(False)

        for (_, o_buf), (_, t_buf) in zip(
            online.named_buffers(), target.named_buffers(), strict=True
        ):
            o_cast = o_buf.detach().to(device=t_buf.device, dtype=t_buf.dtype)
            if t_buf.is_floating_point():
                t_buf.mul_(tau).add_(o_cast, alpha=one_minus_tau)
            else:
                t_buf.copy_(o_cast)

    target.requires_grad_(False)
    target.eval()
    return ema_parameter_distance(online, target)
