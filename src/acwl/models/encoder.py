"""Visual encoder, frame preprocessing, and causal temporal context modules."""

from __future__ import annotations

from collections.abc import Sequence
import math

import torch
from torch import nn


def _validate_positive_int(value: int, name: str) -> int:
    """Validate an integer >= 1, explicitly rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _resolve_group_count(channels: int, requested_groups: int) -> int:
    """Choose the largest GroupNorm group count <= requested_groups dividing channels."""
    for groups in range(min(channels, requested_groups), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def preprocess_rgb_frames(obs_rgb: torch.Tensor) -> torch.Tensor:
    """Validate uint8 RGB frames [..., H, W, 3] (rank 4 or 5) and scale to float32 [..., 3, H, W].

    Args:
        obs_rgb: Tensor of dtype ``torch.uint8`` with shape ``[B, H, W, 3]`` or
            ``[B, T, H, W, 3]`` in RGB channel order.

    Returns:
        Contiguous ``torch.float32`` tensor in ``[0.0, 1.0]`` with shape
        ``[B, 3, H, W]`` or ``[B, T, 3, H, W]``.
    """
    if not isinstance(obs_rgb, torch.Tensor):
        raise TypeError(f"obs_rgb must be a torch.Tensor, got {type(obs_rgb).__name__}")
    if obs_rgb.dtype != torch.uint8:
        raise TypeError(f"obs_rgb must have dtype uint8, got {obs_rgb.dtype}")
    if obs_rgb.ndim not in (4, 5):
        raise ValueError(
            f"obs_rgb must have rank 4 [B, H, W, 3] or 5 [B, T, H, W, 3], got rank {obs_rgb.ndim}"
        )
    if obs_rgb.shape[-1] != 3:
        raise ValueError(
            f"obs_rgb must have 3 RGB channels in the last dimension, got {obs_rgb.shape[-1]}"
        )
    if any(dim <= 0 for dim in obs_rgb.shape[:-1]):
        raise ValueError(
            f"obs_rgb dimensions must all be positive, got shape {tuple(obs_rgb.shape)}"
        )
    return obs_rgb.movedim(-1, -3).contiguous().to(dtype=torch.float32) / 255.0


class PixelEncoder(nn.Module):
    """Compact 4-block strided CNN mapping RGB frames to normalized spatial latent tokens."""

    def __init__(
        self,
        channels: Sequence[int] = (32, 64, 128, 128),
        latent_dim: int = 128,
        target_grid_size: int | None = None,
        num_groups: int = 8,
    ) -> None:
        super().__init__()
        if isinstance(channels, (str, bytes, bytearray)) or not isinstance(
            channels, Sequence
        ):
            raise TypeError(
                f"channels must be a sequence of positive ints, got {type(channels).__name__}"
            )
        if len(channels) == 0:
            raise ValueError("channels must be non-empty")
        validated_channels = tuple(
            _validate_positive_int(int(c) if not isinstance(c, bool) else c, f"channels[{i}]")
            for i, c in enumerate(channels)
        )
        self.channels: tuple[int, ...] = validated_channels
        self.latent_dim: int = _validate_positive_int(latent_dim, "latent_dim")
        self.target_grid_size: int | None = (
            None
            if target_grid_size is None
            else _validate_positive_int(target_grid_size, "target_grid_size")
        )
        self.num_groups: int = _validate_positive_int(num_groups, "num_groups")
        self.min_input_size: int = 2 ** len(self.channels)

        blocks: list[nn.Sequential] = []
        in_ch = 3
        for out_ch in self.channels:
            groups = _resolve_group_count(out_ch, self.num_groups)
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_ch,
                        out_ch,
                        kernel_size=4,
                        stride=2,
                        padding=1,
                        bias=False,
                    ),
                    nn.GroupNorm(groups, out_ch),
                    nn.GELU(),
                )
            )
            in_ch = out_ch

        self.blocks = nn.ModuleList(blocks)
        self.pool: nn.AdaptiveAvgPool2d | None = (
            nn.AdaptiveAvgPool2d((self.target_grid_size, self.target_grid_size))
            if self.target_grid_size is not None
            else None
        )
        self.proj = nn.Conv2d(in_ch, self.latent_dim, kernel_size=1)
        self.out_norm = nn.LayerNorm(self.latent_dim)

    def grid_shape(self, height: int, width: int) -> tuple[int, int]:
        """Compute the output spatial grid shape ``(H_feat, W_feat)`` for input ``(height, width)``."""
        h = _validate_positive_int(height, "height")
        w = _validate_positive_int(width, "width")
        if h < self.min_input_size or w < self.min_input_size:
            raise ValueError(
                f"Input spatial dimensions ({h}, {w}) must be >= {self.min_input_size} "
                f"for {len(self.channels)} stride-2 blocks"
            )
        if self.target_grid_size is not None:
            return (self.target_grid_size, self.target_grid_size)
        for _ in self.channels:
            h = (h + 2 - 4) // 2 + 1
            w = (w + 2 - 4) // 2 + 1
        return (h, w)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode ``uint8 [B, H, W, 3]`` or ``float32 [B, 3, H, W]`` into ``[B, N, D]``."""
        if not isinstance(obs, torch.Tensor):
            raise TypeError(f"obs must be a torch.Tensor, got {type(obs).__name__}")
        if obs.dtype == torch.uint8:
            if obs.ndim != 4:
                raise ValueError(
                    f"PixelEncoder uint8 input must have shape [B, H, W, 3], got {tuple(obs.shape)}"
                )
            x = preprocess_rgb_frames(obs)
        elif obs.dtype == torch.float32:
            if obs.ndim != 4 or obs.shape[1] != 3:
                raise ValueError(
                    f"PixelEncoder float32 input must have shape [B, 3, H, W], got {tuple(obs.shape)}"
                )
            if any(dim <= 0 for dim in obs.shape):
                raise ValueError(
                    f"PixelEncoder input dimensions must be positive, got {tuple(obs.shape)}"
                )
            if not bool(torch.isfinite(obs).all()):
                raise ValueError("PixelEncoder float32 input contains NaN or Inf")
            x = obs
        else:
            raise TypeError(
                f"PixelEncoder expects uint8 [B, H, W, 3] or float32 [B, 3, H, W], got dtype {obs.dtype}"
            )

        if x.shape[2] < self.min_input_size or x.shape[3] < self.min_input_size:
            raise ValueError(
                f"Input spatial dimensions ({x.shape[2]}, {x.shape[3]}) must be >= {self.min_input_size}"
            )

        for block in self.blocks:
            x = block(x)
        if self.pool is not None:
            x = self.pool(x)
        x = self.proj(x)
        # Flatten spatial grid [B, D, H_feat, W_feat] -> [B, N, D]
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        return self.out_norm(tokens)


class ProjectionHead(nn.Module):
    """Two-layer residual MLP projection head ``P_rho`` with output LayerNorm."""

    def __init__(self, latent_dim: int = 128, hidden_dim: int | None = None) -> None:
        super().__init__()
        self.latent_dim = _validate_positive_int(latent_dim, "latent_dim")
        self.hidden_dim = (
            self.latent_dim
            if hidden_dim is None
            else _validate_positive_int(hidden_dim, "hidden_dim")
        )
        self.fc1 = nn.Linear(self.latent_dim, self.hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(self.hidden_dim, self.latent_dim)
        self.norm = nn.LayerNorm(self.latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``[B, N, D]`` tokens via residual MLP + LayerNorm."""
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if x.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Expected last dimension {self.latent_dim}, got {x.shape[-1]}"
            )
        return self.norm(x + self.fc2(self.act(self.fc1(x))))


class TemporalContextModule(nn.Module):
    """Strictly causal per-spatial-token temporal aggregator ``C_psi`` + projection ``P_rho``."""

    def __init__(
        self,
        latent_dim: int = 128,
        max_context_length: int = 32,
        num_heads: int = 4,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.latent_dim = _validate_positive_int(latent_dim, "latent_dim")
        self.max_context_length = _validate_positive_int(
            max_context_length, "max_context_length"
        )
        self.num_heads = _validate_positive_int(num_heads, "num_heads")
        if self.latent_dim % self.num_heads != 0:
            raise ValueError(
                f"latent_dim ({self.latent_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        self.head_dim = self.latent_dim // self.num_heads

        self.pos_embed = nn.Parameter(
            torch.randn(1, self.max_context_length, 1, self.latent_dim) * 0.02
        )
        self.action_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.norm_in = nn.LayerNorm(self.latent_dim)
        self.q_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.k_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.v_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.attn_out = nn.Linear(self.latent_dim, self.latent_dim)
        self.projection_head = ProjectionHead(
            latent_dim=self.latent_dim, hidden_dim=hidden_dim
        )

    def forward(
        self,
        v_seq: torch.Tensor,
        prev_action_embeds: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Aggregate causal context ``v_seq`` (``[B, K, N, D]`` or ``[B, N, D]``) into ``z_t [B, N, D]``."""
        if not isinstance(v_seq, torch.Tensor):
            raise TypeError(f"v_seq must be a torch.Tensor, got {type(v_seq).__name__}")
        if not v_seq.is_floating_point():
            raise TypeError(f"v_seq must have a floating dtype, got {v_seq.dtype}")
        if v_seq.ndim == 3:
            v_seq = v_seq.unsqueeze(1)
        elif v_seq.ndim != 4:
            raise ValueError(
                f"v_seq must have shape [B, K, N, D] or [B, N, D], got {tuple(v_seq.shape)}"
            )

        batch_size, context_len, num_tokens, latent_dim = v_seq.shape
        if batch_size <= 0 or context_len <= 0 or num_tokens <= 0:
            raise ValueError(
                f"v_seq batch, context, and token dimensions must be positive, got {tuple(v_seq.shape)}"
            )
        if latent_dim != self.latent_dim:
            raise ValueError(
                f"v_seq latent_dim {latent_dim} does not match expected {self.latent_dim}"
            )
        if context_len > self.max_context_length:
            raise ValueError(
                f"Context length {context_len} exceeds max_context_length {self.max_context_length}"
            )
        if not bool(torch.isfinite(v_seq).all()):
            raise ValueError("v_seq contains NaN or Inf")

        if context_mask is None:
            mask = torch.ones((batch_size, context_len), dtype=torch.bool, device=v_seq.device)
        else:
            if not isinstance(context_mask, torch.Tensor):
                raise TypeError(
                    f"context_mask must be a torch.Tensor, got {type(context_mask).__name__}"
                )
            if context_mask.dtype != torch.bool:
                raise TypeError(
                    f"context_mask must have dtype torch.bool, got {context_mask.dtype}"
                )
            if context_mask.shape != (batch_size, context_len):
                raise ValueError(
                    f"context_mask must have shape {(batch_size, context_len)}, got {tuple(context_mask.shape)}"
                )
            if not bool(context_mask[:, -1].all()):
                raise ValueError(
                    "Final context position (t = K - 1) must be valid (True) for all batch items"
                )
            mask = context_mask

        if prev_action_embeds is not None:
            if not isinstance(prev_action_embeds, torch.Tensor):
                raise TypeError(
                    f"prev_action_embeds must be a torch.Tensor, got {type(prev_action_embeds).__name__}"
                )
            if not prev_action_embeds.is_floating_point():
                raise TypeError(
                    f"prev_action_embeds must have floating dtype, got {prev_action_embeds.dtype}"
                )
            expected_shape = (batch_size, context_len - 1, latent_dim)
            if prev_action_embeds.shape != expected_shape:
                raise ValueError(
                    f"prev_action_embeds must have shape {expected_shape}, got {tuple(prev_action_embeds.shape)}"
                )
            if prev_action_embeds.numel() > 0 and not bool(torch.isfinite(prev_action_embeds).all()):
                raise ValueError("prev_action_embeds contains NaN or Inf")

        mask_exp = mask.unsqueeze(-1).unsqueeze(-1)  # [B, K, 1, 1]
        zeros_v = torch.zeros_like(v_seq)
        # Zero out masked-out past frames so invalid padded frames cannot contribute.
        x = torch.where(mask_exp, v_seq, zeros_v)
        x = x + self.pos_embed[:, -context_len:].to(dtype=x.dtype) * mask_exp.to(dtype=x.dtype)

        if prev_action_embeds is not None and context_len > 1:
            # Action k transitions frame k -> frame k+1, so both endpoints must be valid.
            action_valid = (mask[:, :-1] & mask[:, 1:]).unsqueeze(-1).unsqueeze(-1)
            safe_actions = torch.where(
                (mask[:, :-1] & mask[:, 1:]).unsqueeze(-1),
                prev_action_embeds,
                torch.zeros_like(prev_action_embeds),
            )
            act_proj = self.action_proj(safe_actions).unsqueeze(2) * action_valid.to(dtype=x.dtype)
            x = torch.cat([x[:, :-1] + act_proj, x[:, -1:]], dim=1)

        x_norm = self.norm_in(x)
        # Only query at the causal anchor index (K - 1) over valid keys 0..K-1.
        q_in = x_norm[:, -1:, :, :].permute(0, 2, 1, 3).reshape(batch_size * num_tokens, 1, latent_dim)
        kv_in = x_norm.permute(0, 2, 1, 3).reshape(batch_size * num_tokens, context_len, latent_dim)

        q = self.q_proj(q_in).view(batch_size * num_tokens, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(batch_size * num_tokens, context_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(batch_size * num_tokens, context_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        key_mask = (
            mask.unsqueeze(1)
            .expand(batch_size, num_tokens, context_len)
            .reshape(batch_size * num_tokens, 1, 1, context_len)
        )
        scores = scores.masked_fill(~key_mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, v).transpose(1, 2).reshape(batch_size, num_tokens, latent_dim)

        c_t = v_seq[:, -1] + self.attn_out(context)
        return self.projection_head(c_t)
