"""Discrete action encoder supporting action-conditioned and action-agnostic baselines."""

from __future__ import annotations

import torch
from torch import nn

from acwl.contracts.types import ActionSpaceSpec
from acwl.models.encoder import _validate_positive_int

_ALLOWED_INTEGER_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


class ActionEncoder(nn.Module):
    """Discrete action embedding ``A_eta`` mapping token IDs to latent conditioning vectors."""

    def __init__(
        self,
        num_actions: int,
        embed_dim: int = 64,
        out_dim: int = 128,
        action_agnostic: bool = False,
    ) -> None:
        super().__init__()
        self.num_actions: int = _validate_positive_int(num_actions, "num_actions")
        self.embed_dim: int = _validate_positive_int(embed_dim, "embed_dim")
        self.out_dim: int = _validate_positive_int(out_dim, "out_dim")
        if not isinstance(action_agnostic, bool):
            raise TypeError(
                f"action_agnostic must be a bool, got {type(action_agnostic).__name__}"
            )
        self.action_agnostic: bool = action_agnostic

        self.embedding = nn.Embedding(self.num_actions, self.embed_dim)
        self.agnostic_embed = nn.Parameter(torch.zeros(self.embed_dim))
        self.proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.out_dim),
            nn.GELU(),
            nn.Linear(self.out_dim, self.out_dim),
        )

    @classmethod
    def from_action_space_spec(
        cls,
        spec: ActionSpaceSpec,
        embed_dim: int = 64,
        out_dim: int = 128,
        action_agnostic: bool = False,
    ) -> ActionEncoder:
        """Construct an ``ActionEncoder`` directly from a runtime-queried ``ActionSpaceSpec``."""
        if not isinstance(spec, ActionSpaceSpec):
            raise TypeError(
                f"spec must be an ActionSpaceSpec, got {type(spec).__name__}"
            )
        return cls(
            num_actions=spec.n,
            embed_dim=embed_dim,
            out_dim=out_dim,
            action_agnostic=action_agnostic,
        )

    def forward(
        self,
        action_tokens: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode integer ``action_tokens`` ``[B]`` or ``[B, H]`` -> ``[B, out_dim]`` or ``[B, H, out_dim]``."""
        if not isinstance(action_tokens, torch.Tensor):
            raise TypeError(
                f"action_tokens must be a torch.Tensor, got {type(action_tokens).__name__}"
            )
        if action_tokens.dtype not in _ALLOWED_INTEGER_DTYPES:
            raise TypeError(
                f"action_tokens must have integer dtype (uint8/int8..int64), got {action_tokens.dtype}"
            )
        if action_tokens.ndim not in (1, 2):
            raise ValueError(
                f"action_tokens must have shape [B] or [B, H], got {tuple(action_tokens.shape)}"
            )
        if any(dim <= 0 for dim in action_tokens.shape):
            raise ValueError(
                f"action_tokens dimensions must be positive, got {tuple(action_tokens.shape)}"
            )

        if valid_mask is not None:
            if not isinstance(valid_mask, torch.Tensor):
                raise TypeError(
                    f"valid_mask must be a torch.Tensor, got {type(valid_mask).__name__}"
                )
            if valid_mask.dtype != torch.bool:
                raise TypeError(
                    f"valid_mask must have dtype torch.bool, got {valid_mask.dtype}"
                )
            if valid_mask.shape != action_tokens.shape:
                raise ValueError(
                    f"valid_mask shape {tuple(valid_mask.shape)} must match action_tokens {tuple(action_tokens.shape)}"
                )
            values_to_check = action_tokens[valid_mask]
        else:
            values_to_check = action_tokens

        if values_to_check.numel() > 0:
            min_val = int(values_to_check.min().item())
            max_val = int(values_to_check.max().item())
            if min_val < 0 or max_val >= self.num_actions:
                raise ValueError(
                    f"action_tokens on valid positions must be in [0, {self.num_actions}), "
                    f"got range [{min_val}, {max_val}]"
                )

        if self.action_agnostic:
            # Completely ignore action_tokens IDs so outputs are invariant to action values/shuffling.
            base = self.proj(self.agnostic_embed)
            view_shape = (*([1] * action_tokens.ndim), self.out_dim)
            out = base.view(*view_shape).expand(*action_tokens.shape, self.out_dim).contiguous()
        else:
            if valid_mask is not None:
                safe_tokens = torch.where(
                    valid_mask,
                    action_tokens.to(dtype=torch.long),
                    torch.zeros_like(action_tokens, dtype=torch.long),
                )
            else:
                safe_tokens = action_tokens.to(dtype=torch.long)
            out = self.proj(self.embedding(safe_tokens))

        if valid_mask is not None:
            out = out * valid_mask.unsqueeze(-1).to(dtype=out.dtype)
        return out
