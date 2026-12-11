"""Action-conditioned latent transition predictor F_theta."""

from __future__ import annotations

import torch
from torch import nn

from acwl.models.encoder import _validate_positive_int


def _validate_grid_shape(
    grid_shape: tuple[int, int] | None,
    num_tokens: int,
) -> tuple[int, int] | None:
    """Validate optional (H_feat, W_feat) matches num_tokens."""
    if grid_shape is None:
        return None
    if not isinstance(grid_shape, (tuple, list)) or len(grid_shape) != 2:
        raise ValueError(
            f"grid_shape must be a 2-tuple (H_feat, W_feat), got {grid_shape!r}"
        )
    h_feat = _validate_positive_int(grid_shape[0], "grid_shape[0]")
    w_feat = _validate_positive_int(grid_shape[1], "grid_shape[1]")
    if h_feat * w_feat != num_tokens:
        raise ValueError(
            f"grid_shape {(h_feat, w_feat)} product ({h_feat * w_feat}) "
            f"does not match num_tokens ({num_tokens})"
        )
    return (h_feat, w_feat)


class ActionConditionedPredictor(nn.Module):
    """Residual FiLM-conditioned transition model ``F_theta`` over spatial latent tokens."""

    def __init__(self, latent_dim: int = 128, hidden_dim: int = 128) -> None:
        super().__init__()
        self.latent_dim: int = _validate_positive_int(latent_dim, "latent_dim")
        self.hidden_dim: int = _validate_positive_int(hidden_dim, "hidden_dim")

        self.norm1 = nn.LayerNorm(self.latent_dim)
        self.spatial_conv = nn.Conv2d(
            self.latent_dim,
            self.latent_dim,
            kernel_size=3,
            padding=1,
            groups=self.latent_dim,
        )
        self.film = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 2 * self.latent_dim),
        )
        self.mlp = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )

    def step(
        self,
        z_hat: torch.Tensor,
        action_embed: torch.Tensor,
        grid_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Advance latent tokens ``[B, N, D]`` by one step conditioned on ``action_embed [B, D]``."""
        if not isinstance(z_hat, torch.Tensor):
            raise TypeError(f"z_hat must be a torch.Tensor, got {type(z_hat).__name__}")
        if not z_hat.is_floating_point():
            raise TypeError(f"z_hat must have floating dtype, got {z_hat.dtype}")
        if z_hat.ndim != 3:
            raise ValueError(
                f"z_hat must have shape [B, N, D], got {tuple(z_hat.shape)}"
            )
        batch_size, num_tokens, latent_dim = z_hat.shape
        if batch_size <= 0 or num_tokens <= 0:
            raise ValueError(
                f"z_hat batch and token dims must be positive, got {tuple(z_hat.shape)}"
            )
        if latent_dim != self.latent_dim:
            raise ValueError(
                f"z_hat latent_dim {latent_dim} does not match expected {self.latent_dim}"
            )
        if not bool(torch.isfinite(z_hat).all()):
            raise ValueError("z_hat contains NaN or Inf")

        if not isinstance(action_embed, torch.Tensor):
            raise TypeError(
                f"action_embed must be a torch.Tensor, got {type(action_embed).__name__}"
            )
        if not action_embed.is_floating_point():
            raise TypeError(
                f"action_embed must have floating dtype, got {action_embed.dtype}"
            )
        if action_embed.shape != (batch_size, self.latent_dim):
            raise ValueError(
                f"action_embed must have shape {(batch_size, self.latent_dim)}, "
                f"got {tuple(action_embed.shape)}"
            )
        if not bool(torch.isfinite(action_embed).all()):
            raise ValueError("action_embed contains NaN or Inf")

        validated_grid = _validate_grid_shape(grid_shape, num_tokens)

        h = self.norm1(z_hat)
        if validated_grid is not None:
            h_feat, w_feat = validated_grid
            h_spatial = h.transpose(1, 2).reshape(batch_size, self.latent_dim, h_feat, w_feat)
            h_spatial = self.spatial_conv(h_spatial)
            h = h + h_spatial.reshape(batch_size, self.latent_dim, num_tokens).transpose(1, 2)

        gamma, beta = self.film(action_embed).chunk(2, dim=-1)
        h = h * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        delta = self.mlp(h)
        return z_hat + delta

    def rollout(
        self,
        z_start: torch.Tensor,
        action_embeds: torch.Tensor,
        grid_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Autoregressively roll out ``z_start [B, N, D]`` over ``action_embeds [B, H, D]`` -> ``[B, H, N, D]``."""
        if not isinstance(z_start, torch.Tensor):
            raise TypeError(
                f"z_start must be a torch.Tensor, got {type(z_start).__name__}"
            )
        if z_start.ndim != 3:
            raise ValueError(
                f"z_start must have shape [B, N, D], got {tuple(z_start.shape)}"
            )
        if not isinstance(action_embeds, torch.Tensor):
            raise TypeError(
                f"action_embeds must be a torch.Tensor, got {type(action_embeds).__name__}"
            )
        if not action_embeds.is_floating_point():
            raise TypeError(
                f"action_embeds must have floating dtype, got {action_embeds.dtype}"
            )
        if action_embeds.ndim != 3:
            raise ValueError(
                f"action_embeds must have shape [B, H, D], got {tuple(action_embeds.shape)}"
            )
        batch_size = z_start.shape[0]
        horizon = action_embeds.shape[1]
        if horizon <= 0:
            raise ValueError(f"Rollout horizon H must be >= 1, got {horizon}")
        if action_embeds.shape != (batch_size, horizon, self.latent_dim):
            raise ValueError(
                f"action_embeds must have shape {(batch_size, horizon, self.latent_dim)}, "
                f"got {tuple(action_embeds.shape)}"
            )

        validated_grid = _validate_grid_shape(grid_shape, z_start.shape[1])

        z_hat = z_start
        preds: list[torch.Tensor] = []
        for k in range(horizon):
            # Free-running autoregressive rollout: step k+1 consumes predicted z_hat from step k.
            z_hat = self.step(z_hat, action_embeds[:, k], grid_shape=validated_grid)
            preds.append(z_hat)
        return torch.stack(preds, dim=1)
