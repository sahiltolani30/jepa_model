"""Shared canonical spatial key projection and outcome delta operators for ACWL M3."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

from acwl.memory.ops import validate_int


def _validate_grid_shape(
    grid_shape: tuple[int, int] | Sequence[int],
    num_tokens: int,
) -> tuple[int, int]:
    """Validate spatial grid ``(H_feat, W_feat)`` matches ``num_tokens``."""
    if isinstance(grid_shape, (str, bytes, bytearray)) or not isinstance(
        grid_shape, Sequence
    ):
        raise TypeError(
            f"grid_shape must be a 2-tuple (H_feat, W_feat), got {type(grid_shape).__name__}"
        )
    if len(grid_shape) != 2:
        raise ValueError(
            f"grid_shape must have length 2 (H_feat, W_feat), got {tuple(grid_shape)!r}"
        )
    h_feat = validate_int(grid_shape[0], "grid_shape[0]", min_value=1)
    w_feat = validate_int(grid_shape[1], "grid_shape[1]", min_value=1)
    if h_feat * w_feat != num_tokens:
        raise ValueError(
            f"grid_shape {(h_feat, w_feat)} product ({h_feat * w_feat}) "
            f"does not match num_tokens ({num_tokens})"
        )
    return (h_feat, w_feat)


def _validate_latent_tokens(tokens: torch.Tensor, name: str) -> tuple[int, int, int]:
    """Validate a ``float32 [B, N, D]`` latent token tensor."""
    if not isinstance(tokens, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tokens).__name__}")
    if tokens.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32, got {tokens.dtype}")
    if tokens.ndim != 3:
        raise ValueError(f"{name} must have shape [B, N, D], got {tuple(tokens.shape)}")
    batch_size, num_tokens, latent_dim = tokens.shape
    if batch_size <= 0 or num_tokens <= 0 or latent_dim <= 0:
        raise ValueError(
            f"{name} dimensions must all be positive, got {tuple(tokens.shape)}"
        )
    if not bool(torch.isfinite(tokens).all().item()):
        raise ValueError(f"{name} contains NaN or Inf")
    return batch_size, num_tokens, latent_dim


def _adaptive_avg_pool_2d_safe(
    spatial: torch.Tensor,
    out_size: tuple[int, int],
) -> torch.Tensor:
    """Apply 2D adaptive average pooling safely across CPU and Apple MPS.

    PyTorch MPS raises ``RuntimeError`` in ``F.adaptive_avg_pool2d`` whenever input
    spatial dimensions are not divisible by ``out_size`` (e.g. ``10x10 -> 4x4``).
    For non-divisible MPS inputs, compute the exact same bin-averaging operator via
    separable matrix multiplication on MPS without CPU-MPS synchronization.
    """
    _, _, h_in, w_in = spatial.shape
    out_h, out_w = out_size
    if spatial.device.type != "mps" or (h_in % out_h == 0 and w_in % out_w == 0):
        return F.adaptive_avg_pool2d(spatial, (out_h, out_w))

    w_h = _bin_avg_matrix(h_in, out_h, device=spatial.device, dtype=spatial.dtype)
    w_w = _bin_avg_matrix(w_in, out_w, device=spatial.device, dtype=spatial.dtype)
    return torch.matmul(torch.matmul(w_h, spatial), w_w.t())


def _bin_avg_matrix(
    in_size: int,
    out_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build exact ``AdaptiveAvgPool2d`` 1D bin-averaging matrix ``[out_size, in_size]``."""
    mat = torch.zeros((out_size, in_size), dtype=dtype)
    for idx in range(out_size):
        start = math.floor(idx * in_size / out_size)
        end = math.ceil((idx + 1) * in_size / out_size)
        mat[idx, start:end] = 1.0 / float(end - start)
    return mat.to(device=device)


def project_spatial_key(
    tokens: torch.Tensor,
    grid_shape: tuple[int, int],
    key_grid_size: int = 2,
) -> torch.Tensor:
    """Project latent tokens ``[B, N, D]`` into canonical unit L2-normalized spatial keys ``[B, g_k^2 * D]``.

    Implements the unified canonical metric space ``S = LayerNorm_D(tokens)`` followed by
    2D adaptive average pooling to ``(g_k, g_k)``, flattening, and L2 normalization.
    """
    batch_size, num_tokens, latent_dim = _validate_latent_tokens(tokens, "tokens")
    h_feat, w_feat = _validate_grid_shape(grid_shape, num_tokens)
    g_k = validate_int(key_grid_size, "key_grid_size", min_value=1)

    normed = F.layer_norm(tokens, (latent_dim,), eps=1e-5)
    spatial = normed.transpose(1, 2).reshape(batch_size, latent_dim, h_feat, w_feat)
    pooled = _adaptive_avg_pool_2d_safe(spatial, (g_k, g_k))
    flat = pooled.permute(0, 2, 3, 1).reshape(batch_size, g_k * g_k * latent_dim)
    return F.normalize(flat, p=2, dim=-1, eps=1e-8).contiguous()


@torch.no_grad()
def compute_outcome_delta(
    cur_tokens: torch.Tensor,
    next_tokens: torch.Tensor,
    grid_shape: tuple[int, int],
    value_grid_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute compact transition outcome deltas ``[B, N_mem, D]`` and dedup keys ``[B, N_mem * D]``.

    Runs strictly under ``torch.no_grad()`` in canonical space ``S``. Static zero-change
    transitions (``||delta||_2 <= 1e-6``) map to an exact zero ``outcome_delta_key`` vector.
    """
    batch_size, num_tokens, latent_dim = _validate_latent_tokens(cur_tokens, "cur_tokens")
    _validate_latent_tokens(next_tokens, "next_tokens")
    if next_tokens.shape != cur_tokens.shape:
        raise ValueError(
            f"next_tokens shape {tuple(next_tokens.shape)} must match "
            f"cur_tokens shape {tuple(cur_tokens.shape)}"
        )
    if next_tokens.device != cur_tokens.device:
        raise ValueError(
            f"next_tokens device ({next_tokens.device}) must match "
            f"cur_tokens device ({cur_tokens.device})"
        )
    h_feat, w_feat = _validate_grid_shape(grid_shape, num_tokens)
    g_v = validate_int(value_grid_size, "value_grid_size", min_value=1)

    ln_cur = F.layer_norm(cur_tokens.detach(), (latent_dim,), eps=1e-5)
    ln_next = F.layer_norm(next_tokens.detach(), (latent_dim,), eps=1e-5)
    delta = ln_next - ln_cur

    spatial = delta.transpose(1, 2).reshape(batch_size, latent_dim, h_feat, w_feat)
    pooled = _adaptive_avg_pool_2d_safe(spatial, (g_v, g_v))
    num_mem = g_v * g_v
    outcome_delta_compact = (
        pooled.permute(0, 2, 3, 1).reshape(batch_size, num_mem, latent_dim).contiguous()
    )

    flat = outcome_delta_compact.reshape(batch_size, num_mem * latent_dim)
    norms = flat.norm(p=2, dim=-1, keepdim=True)
    is_nonzero = norms > 1e-6
    safe_norms = torch.where(is_nonzero, norms, torch.ones_like(norms))
    outcome_delta_key = torch.where(
        is_nonzero, flat / safe_norms, torch.zeros_like(flat)
    ).contiguous()
    return outcome_delta_compact, outcome_delta_key
