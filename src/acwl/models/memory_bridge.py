"""Memory-conditioned residual latent bridge for ACWL M3."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from acwl.memory.ops import (
    canonical_device,
    safe_masked_softmax,
    validate_finite_float,
    validate_int,
)
from acwl.memory.retriever import RetrievedMemoryBatch


@dataclass(frozen=True)
class BridgeOutput:
    """Residual latent correction and scalar gate values from ``MemoryConditionedBridge``."""

    z_hat_mem: torch.Tensor
    gate_values: torch.Tensor


class MemoryConditionedBridge(nn.Module):
    """Multi-head cross-attention residual bridge with zero-init confidence gating.

    Uses ``safe_masked_softmax`` directly (never ``nn.MultiheadAttention``) and guarantees
    bit-for-bit parity (``max_abs_diff == 0.0``) with ``z_hat_base`` on empty/all-invalid
    rows and when ``alpha_mem == 0.0``.
    """

    def __init__(
        self,
        *,
        latent_dim: int = 128,
        num_heads: int = 4,
        num_mem_tokens: int = 4,
        mlp_hidden_dim: int | None = None,
        init_alpha_mem: float = 0.0,
    ) -> None:
        super().__init__()
        self.latent_dim: int = validate_int(latent_dim, "latent_dim", min_value=1)
        self.num_heads: int = validate_int(num_heads, "num_heads", min_value=1)
        self.num_mem_tokens: int = validate_int(
            num_mem_tokens, "num_mem_tokens", min_value=1
        )
        if self.latent_dim % self.num_heads != 0:
            raise ValueError(
                f"latent_dim ({self.latent_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        self.head_dim: int = self.latent_dim // self.num_heads

        if mlp_hidden_dim is None:
            hidden_dim = self.latent_dim * 2
        else:
            hidden_dim = validate_int(mlp_hidden_dim, "mlp_hidden_dim", min_value=1)
        self.mlp_hidden_dim: int = hidden_dim

        alpha_init = validate_finite_float(init_alpha_mem, "init_alpha_mem")

        self.q_norm = nn.LayerNorm(self.latent_dim)
        self.q_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.k_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.v_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.out_proj = nn.Linear(self.latent_dim, self.latent_dim)

        self.mlp = nn.Sequential(
            nn.Linear(self.latent_dim, self.mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(self.mlp_hidden_dim, self.latent_dim),
        )

        self.alpha_mem = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))
        self.gate_weight = nn.Parameter(torch.ones((), dtype=torch.float32))
        self.gate_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(
        self,
        z_hat_base: torch.Tensor,
        retrieved: RetrievedMemoryBatch,
    ) -> BridgeOutput:
        """Apply memory-conditioned residual correction to ``z_hat_base [B, N, D]``."""
        if not isinstance(z_hat_base, torch.Tensor):
            raise TypeError(
                f"z_hat_base must be a torch.Tensor, got {type(z_hat_base).__name__}"
            )
        if z_hat_base.dtype != torch.float32:
            raise TypeError(
                f"z_hat_base must have dtype torch.float32, got {z_hat_base.dtype}"
            )
        if z_hat_base.ndim != 3:
            raise ValueError(
                f"z_hat_base must have rank 3 [B, N, D], got shape {tuple(z_hat_base.shape)}"
            )
        batch_size, num_tokens, latent_dim = z_hat_base.shape
        if batch_size <= 0 or num_tokens <= 0 or latent_dim != self.latent_dim:
            raise ValueError(
                f"z_hat_base must have shape [B>=1, N>=1, D={self.latent_dim}], "
                f"got {tuple(z_hat_base.shape)}"
            )
        if not bool(torch.isfinite(z_hat_base).all().item()):
            raise ValueError("z_hat_base contains NaN or Inf")

        if not isinstance(retrieved, RetrievedMemoryBatch):
            raise TypeError(
                f"retrieved must be a RetrievedMemoryBatch, got {type(retrieved).__name__}"
            )

        ret_b, top_m, ret_n_mem, ret_d = retrieved.outcome_deltas.shape
        if ret_b != batch_size:
            raise ValueError(
                f"retrieved batch size ({ret_b}) must match z_hat_base ({batch_size})"
            )
        if ret_n_mem != self.num_mem_tokens:
            raise ValueError(
                f"retrieved num_mem_tokens ({ret_n_mem}) must match bridge ({self.num_mem_tokens})"
            )
        if ret_d != self.latent_dim:
            raise ValueError(
                f"retrieved latent_dim ({ret_d}) must match bridge ({self.latent_dim})"
            )

        bridge_dev = canonical_device(self.alpha_mem.device)
        z_dev = canonical_device(z_hat_base.device)
        ret_dev = canonical_device(retrieved.outcome_deltas.device)
        if z_dev != bridge_dev or ret_dev != bridge_dev:
            raise ValueError(
                f"Device mismatch across z_hat_base ({z_dev}), retrieved ({ret_dev}), "
                f"and bridge ({bridge_dev})"
            )

        row_has_mem = retrieved.valid_mask.any(dim=-1)
        if not bool(row_has_mem.any().item()):
            # Exact bypass: zero bit alteration on z_hat_base and zero grad to bridge params.
            gate_zeros = torch.zeros(
                (batch_size,), dtype=torch.float32, device=z_hat_base.device
            )
            return BridgeOutput(z_hat_mem=z_hat_base, gate_values=gate_zeros)

        q = self.q_proj(self.q_norm(z_hat_base))
        q = q.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        # Build K, V from unscaled outcome_deltas and apply log(weights) retrieval prior to logits (R8).
        kv_in = retrieved.outcome_deltas.reshape(
            batch_size, top_m * ret_n_mem, self.latent_dim
        )
        k = self.k_proj(kv_in).view(
            batch_size, top_m * ret_n_mem, self.num_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(kv_in).view(
            batch_size, top_m * ret_n_mem, self.num_heads, self.head_dim
        ).transpose(1, 2)

        token_weights = (
            retrieved.weights.unsqueeze(-1)
            .expand(batch_size, top_m, ret_n_mem)
            .reshape(batch_size, top_m * ret_n_mem)
        )
        kv_valid = (
            retrieved.valid_mask.unsqueeze(-1)
            .expand(batch_size, top_m, ret_n_mem)
            .reshape(batch_size, top_m * ret_n_mem)
            & (token_weights > 0.0)
        )
        log_prior = torch.where(
            token_weights > 0.0,
            torch.log(token_weights.clamp_min(1e-12)),
            torch.zeros_like(token_weights),
        )
        logits = (
            torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
            + log_prior.unsqueeze(1).unsqueeze(2)
        )
        attn_weights = safe_masked_softmax(
            logits,
            kv_valid.unsqueeze(1).unsqueeze(2).expand_as(logits),
            dim=-1,
        )
        attn_out = torch.matmul(attn_weights, v)
        attn_out = attn_out.transpose(1, 2).reshape(
            batch_size, num_tokens, self.latent_dim
        )
        attn_out = self.out_proj(attn_out)
        residual = self.mlp(attn_out)

        g_conf = torch.sigmoid(
            self.gate_weight * retrieved.max_similarity + self.gate_bias
        )
        gate_values = (
            torch.tanh(self.alpha_mem)
            * g_conf
            * row_has_mem.to(dtype=torch.float32)
        )
        delta = gate_values.unsqueeze(-1).unsqueeze(-1) * residual
        z_hat_mem = torch.where(
            row_has_mem.unsqueeze(-1).unsqueeze(-1),
            z_hat_base + delta,
            z_hat_base,
        )
        return BridgeOutput(z_hat_mem=z_hat_mem, gate_values=gate_values)
