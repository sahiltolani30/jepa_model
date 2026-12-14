"""Composite JEPA-inspired action-conditioned world model and EMA target isolation."""

from __future__ import annotations

from collections.abc import Sequence
import copy
from dataclasses import dataclass
import math

import torch
from torch import nn

from acwl.contracts.types import ActionSpaceSpec
from acwl.models.action_encoder import ActionEncoder
from acwl.models.dynamics import ActionConditionedPredictor
from acwl.models.encoder import PixelEncoder, TemporalContextModule


@dataclass(frozen=True)
class WorldModelOutput:
    """Outputs produced by a forward pass of :class:`WorldModel`."""

    z_context: torch.Tensor
    pred_latents: torch.Tensor
    target_latents: torch.Tensor | None
    action_embeds: torch.Tensor


def _accum_dtype(device: torch.device | str) -> torch.dtype:
    """Return float32 on MPS (which lacks float64 support) and float64 elsewhere."""
    return torch.float32 if torch.device(device).type == "mps" else torch.float64


def _validate_ema_decay(decay: float) -> float:
    """Validate EMA decay rate in [0.0, 1.0], rejecting booleans and non-finite values."""
    if isinstance(decay, bool) or not isinstance(decay, (int, float)):
        raise TypeError(f"decay must be a float, got {type(decay).__name__}")
    val = float(decay)
    if not math.isfinite(val):
        raise ValueError(f"decay must be finite, got {decay}")
    if val < 0.0 or val > 1.0:
        raise ValueError(f"decay must be in [0.0, 1.0], got {val}")
    return val


def _extract_hw(obs: torch.Tensor) -> tuple[int, int]:
    """Extract (height, width) from 4D/5D uint8 HWC or float32 CHW tensor."""
    if not isinstance(obs, torch.Tensor):
        raise TypeError(f"obs must be a torch.Tensor, got {type(obs).__name__}")
    if obs.ndim not in (4, 5):
        raise ValueError(f"obs must have rank 4 or 5, got rank {obs.ndim}")
    if obs.dtype == torch.uint8:
        if obs.shape[-1] != 3:
            raise ValueError(
                f"uint8 obs must have 3 channels last, got shape {tuple(obs.shape)}"
            )
        return int(obs.shape[-3]), int(obs.shape[-2])
    if obs.dtype == torch.float32:
        if obs.shape[-3] != 3:
            raise ValueError(
                f"float32 obs must have 3 channels at dim -3, got shape {tuple(obs.shape)}"
            )
        return int(obs.shape[-2]), int(obs.shape[-1])
    raise TypeError(
        f"obs must have dtype uint8 [..., H, W, 3] or float32 [..., 3, H, W], got {obs.dtype}"
    )


class WorldModel(nn.Module):
    """Action-conditioned latent world model with stop-gradient EMA target encoder."""

    def __init__(
        self,
        num_actions: int,
        *,
        channels: Sequence[int] = (32, 64, 128, 128),
        latent_dim: int = 128,
        predictor_hidden_dim: int = 128,
        action_embed_dim: int = 64,
        max_context_length: int = 32,
        target_grid_size: int | None = None,
        action_agnostic: bool = False,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.online_encoder = PixelEncoder(
            channels=channels,
            latent_dim=latent_dim,
            target_grid_size=target_grid_size,
        )
        self.target_encoder = copy.deepcopy(self.online_encoder)
        self.target_encoder.requires_grad_(False)
        self.target_encoder.eval()

        self.context_module = TemporalContextModule(
            latent_dim=latent_dim,
            max_context_length=max_context_length,
            num_heads=num_heads,
            hidden_dim=predictor_hidden_dim,
        )
        self.action_encoder = ActionEncoder(
            num_actions=num_actions,
            embed_dim=action_embed_dim,
            out_dim=latent_dim,
            action_agnostic=action_agnostic,
        )
        self.predictor = ActionConditionedPredictor(
            latent_dim=latent_dim,
            hidden_dim=predictor_hidden_dim,
        )

        self.num_actions: int = self.action_encoder.num_actions
        self.latent_dim: int = self.online_encoder.latent_dim
        self.action_agnostic: bool = self.action_encoder.action_agnostic

    @classmethod
    def from_action_space_spec(
        cls,
        spec: ActionSpaceSpec,
        **kwargs: object,
    ) -> WorldModel:
        """Construct a ``WorldModel`` using ``spec.n`` queried from ``ActionSpaceSpec``."""
        if not isinstance(spec, ActionSpaceSpec):
            raise TypeError(
                f"spec must be an ActionSpaceSpec, got {type(spec).__name__}"
            )
        return cls(num_actions=spec.n, **kwargs)  # type: ignore[arg-type]

    def train(self, mode: bool = True) -> WorldModel:
        """Set training mode for online modules while keeping ``target_encoder`` in eval mode."""
        super().train(mode)
        self.target_encoder.eval()
        self.target_encoder.requires_grad_(False)
        return self

    def encode_online(self, obs_hwc: torch.Tensor) -> torch.Tensor:
        """Encode 4D ``[B, H, W, 3]`` or 5D ``[B, T, H, W, 3]`` observations with ``online_encoder``."""
        _extract_hw(obs_hwc)
        if obs_hwc.ndim == 4:
            return self.online_encoder(obs_hwc)
        batch_size, seq_len = obs_hwc.shape[:2]
        if batch_size <= 0 or seq_len <= 0:
            raise ValueError(
                f"obs_hwc batch and sequence dims must be positive, got {tuple(obs_hwc.shape)}"
            )
        flat = obs_hwc.reshape(batch_size * seq_len, *obs_hwc.shape[2:])
        tokens = self.online_encoder(flat)
        return tokens.view(batch_size, seq_len, tokens.shape[1], tokens.shape[2])

    def encode_target(self, obs_hwc: torch.Tensor) -> torch.Tensor:
        """Encode observations under ``torch.no_grad()`` and ``.eval()``, returning detached targets."""
        _extract_hw(obs_hwc)
        self.target_encoder.eval()
        with torch.no_grad():
            if obs_hwc.ndim == 4:
                return self.target_encoder(obs_hwc).detach()
            batch_size, seq_len = obs_hwc.shape[:2]
            if batch_size <= 0 or seq_len <= 0:
                raise ValueError(
                    f"obs_hwc batch and sequence dims must be positive, got {tuple(obs_hwc.shape)}"
                )
            flat = obs_hwc.reshape(batch_size * seq_len, *obs_hwc.shape[2:])
            tokens = self.target_encoder(flat)
            return tokens.view(batch_size, seq_len, tokens.shape[1], tokens.shape[2]).detach()

    def encode_context(
        self,
        context_obs_hwc: torch.Tensor,
        context_actions: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a causal context window ``[B, K, H, W, 3]`` (or ``[B, H, W, 3]``) -> ``[B, N, D]``."""
        _extract_hw(context_obs_hwc)
        if context_obs_hwc.ndim == 4:
            obs_seq = context_obs_hwc.unsqueeze(1)
        else:
            obs_seq = context_obs_hwc

        batch_size, context_len = obs_seq.shape[:2]
        v_seq = self.encode_online(obs_seq)

        if context_mask is not None:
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
                    f"context_mask shape {tuple(context_mask.shape)} must match {(batch_size, context_len)}"
                )
            # Zero masked-out frame tokens before temporal aggregation.
            v_seq = torch.where(
                context_mask.unsqueeze(-1).unsqueeze(-1),
                v_seq,
                torch.zeros_like(v_seq),
            )

        prev_action_embeds: torch.Tensor | None = None
        if context_actions is not None:
            if not isinstance(context_actions, torch.Tensor):
                raise TypeError(
                    f"context_actions must be a torch.Tensor, got {type(context_actions).__name__}"
                )
            if context_len == 1:
                if context_actions.shape != (batch_size, 0):
                    raise ValueError(
                        f"For context length 1, context_actions must have shape {(batch_size, 0)}, "
                        f"got {tuple(context_actions.shape)}"
                    )
            else:
                if context_actions.shape != (batch_size, context_len - 1):
                    raise ValueError(
                        f"context_actions must have shape {(batch_size, context_len - 1)}, "
                        f"got {tuple(context_actions.shape)}"
                    )
                action_valid = (
                    None
                    if context_mask is None
                    else (context_mask[:, :-1] & context_mask[:, 1:])
                )
                prev_action_embeds = self.action_encoder(
                    context_actions, valid_mask=action_valid
                )

        return self.context_module(
            v_seq,
            prev_action_embeds=prev_action_embeds,
            context_mask=context_mask,
        )

    def rollout_from_latent(
        self,
        z_start: torch.Tensor,
        rollout_actions: torch.Tensor,
        grid_shape: tuple[int, int] | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Roll out predicted latents ``[B, H, N, D]`` from ``z_start [B, N, D]`` and ``rollout_actions [B, H]``."""
        if not isinstance(rollout_actions, torch.Tensor) or rollout_actions.ndim != 2:
            raise ValueError("rollout_actions must have shape [B, H]")
        action_embeds = self.action_encoder(rollout_actions, valid_mask=action_mask)
        return self.predictor.rollout(z_start, action_embeds, grid_shape=grid_shape)

    def forward(
        self,
        context_obs_hwc: torch.Tensor,
        rollout_actions: torch.Tensor,
        target_obs_hwc: torch.Tensor | None = None,
        context_actions: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> WorldModelOutput:
        """Run context encoding, action-conditioned latent rollout, and optional stop-gradient target encoding."""
        h_img, w_img = _extract_hw(context_obs_hwc)
        grid_shape = self.online_encoder.grid_shape(h_img, w_img)

        z_context = self.encode_context(
            context_obs_hwc,
            context_actions=context_actions,
            context_mask=context_mask,
        )
        batch_size = z_context.shape[0]

        if not isinstance(rollout_actions, torch.Tensor):
            raise TypeError(
                f"rollout_actions must be a torch.Tensor, got {type(rollout_actions).__name__}"
            )
        if rollout_actions.ndim != 2 or rollout_actions.shape[0] != batch_size:
            raise ValueError(
                f"rollout_actions must have shape [B={batch_size}, H], got {tuple(rollout_actions.shape)}"
            )
        horizon = rollout_actions.shape[1]
        if horizon <= 0:
            raise ValueError(f"rollout_actions horizon H must be >= 1, got {horizon}")

        action_embeds = self.action_encoder(rollout_actions, valid_mask=action_mask)
        pred_latents = self.predictor.rollout(
            z_context, action_embeds, grid_shape=grid_shape
        )

        target_latents: torch.Tensor | None = None
        if target_obs_hwc is not None:
            th, tw = _extract_hw(target_obs_hwc)
            if target_obs_hwc.ndim != 5:
                raise ValueError(
                    f"target_obs_hwc must have rank 5 [B, H, ...], got shape {tuple(target_obs_hwc.shape)}"
                )
            if target_obs_hwc.shape[0] != batch_size or target_obs_hwc.shape[1] != horizon:
                raise ValueError(
                    f"target_obs_hwc batch/horizon dims {tuple(target_obs_hwc.shape[:2])} "
                    f"must match {(batch_size, horizon)}"
                )
            if (th, tw) != (h_img, w_img):
                raise ValueError(
                    f"target_obs_hwc spatial dims {(th, tw)} must match context_obs_hwc {(h_img, w_img)}"
                )
            target_latents = self.encode_target(target_obs_hwc)

        return WorldModelOutput(
            z_context=z_context,
            pred_latents=pred_latents,
            target_latents=target_latents,
            action_embeds=action_embeds,
        )

    def sync_target(self) -> None:
        """Copy all parameters and buffers from ``online_encoder`` to ``target_encoder``."""
        with torch.no_grad():
            for p_on, p_tgt in zip(
                self.online_encoder.parameters(),
                self.target_encoder.parameters(),
                strict=True,
            ):
                p_tgt.data.copy_(p_on.data)
                p_tgt.requires_grad_(False)
            for b_on, b_tgt in zip(
                self.online_encoder.buffers(),
                self.target_encoder.buffers(),
                strict=True,
            ):
                b_tgt.data.copy_(b_on.data)
        self.target_encoder.eval()

    def ema_update(self, decay: float) -> float:
        """Update ``target_encoder`` via EMA ``target = decay * target + (1 - decay) * online``."""
        tau = _validate_ema_decay(decay)
        with torch.no_grad():
            for p_on, p_tgt in zip(
                self.online_encoder.parameters(),
                self.target_encoder.parameters(),
                strict=True,
            ):
                p_tgt.data.mul_(tau).add_(p_on.data, alpha=1.0 - tau)
                p_tgt.requires_grad_(False)
            for b_on, b_tgt in zip(
                self.online_encoder.buffers(),
                self.target_encoder.buffers(),
                strict=True,
            ):
                if b_tgt.is_floating_point():
                    b_tgt.data.mul_(tau).add_(b_on.data, alpha=1.0 - tau)
                else:
                    b_tgt.data.copy_(b_on.data)

            self.target_encoder.eval()

            online_device = next(self.online_encoder.parameters()).device
            acc_dtype = _accum_dtype(online_device)
            sq_sum = torch.zeros((), dtype=acc_dtype, device=online_device)
            for p_on, p_tgt in zip(
                self.online_encoder.parameters(),
                self.target_encoder.parameters(),
                strict=True,
            ):
                diff = (p_on.detach() - p_tgt.detach()).to(dtype=acc_dtype)
                sq_sum = sq_sum + torch.sum(diff * diff)
            return float(torch.sqrt(sq_sum).item())

    def online_parameters(self) -> list[nn.Parameter]:
        """Return all trainable online parameters, strictly excluding ``target_encoder``."""
        return [
            param
            for name, param in self.named_parameters()
            if not name.startswith("target_encoder.")
        ]

    def assert_target_isolated(self) -> None:
        """Verify ``target_encoder`` is in eval mode, has no grads, and shares no storage with ``online_encoder``."""
        if self.target_encoder.training:
            raise AssertionError("target_encoder must remain in eval() mode")
        online_ptrs = {p.data_ptr() for p in self.online_encoder.parameters()}
        online_ids = {id(p) for p in self.online_encoder.parameters()}
        for name, param in self.target_encoder.named_parameters():
            if param.requires_grad:
                raise AssertionError(
                    f"target_encoder parameter {name!r} must have requires_grad=False"
                )
            if param.grad is not None:
                raise AssertionError(
                    f"target_encoder parameter {name!r} must have grad=None"
                )
            if id(param) in online_ids or param.data_ptr() in online_ptrs:
                raise AssertionError(
                    f"target_encoder parameter {name!r} shares storage with online_encoder"
                )
