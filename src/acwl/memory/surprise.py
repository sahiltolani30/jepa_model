"""Online and offline prediction-error surprise scoring in canonical space S."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from acwl.memory.keys import _validate_latent_tokens
from acwl.memory.ops import validate_finite_float, validate_non_empty_str


@dataclass(frozen=True)
class SurpriseScoreResult:
    """Post-step surprise, prediction error, and salience scalars for one batch ``[B]``."""

    pred_error: torch.Tensor
    latent_delta: torch.Tensor
    surprise: torch.Tensor
    salience: torch.Tensor


@dataclass
class _RunningEnvStats:
    """Scalar CPU EMA statistics for a single environment ID."""

    count: int = 0
    mean: float = 0.0
    var: float = 0.0


class SurpriseScorer:
    """Computes Huber prediction error, latent state-change salience, and per-env z-scored surprise."""

    def __init__(
        self,
        *,
        huber_delta: float = 1.0,
        ema_decay: float = 0.99,
        clip_z: float = 10.0,
        eps: float = 1e-6,
    ) -> None:
        self.huber_delta: float = validate_finite_float(
            huber_delta, "huber_delta", strictly_positive=True
        )
        self.ema_decay: float = validate_finite_float(
            ema_decay, "ema_decay", min_value=0.0, max_value=1.0, upper_open=True
        )
        self.clip_z: float = validate_finite_float(
            clip_z, "clip_z", strictly_positive=True
        )
        self.eps: float = validate_finite_float(eps, "eps", strictly_positive=True)
        self._env_stats: dict[str, _RunningEnvStats] = {}

    def get_stats(self, env_id: str) -> tuple[int, float, float]:
        """Return ``(count, mean, std)`` for ``env_id`` (``(0, 0.0, 0.0)`` if unseen)."""
        key = validate_non_empty_str(env_id, "env_id")
        stats = self._env_stats.get(key)
        if stats is None:
            return (0, 0.0, 0.0)
        return (stats.count, stats.mean, math.sqrt(max(stats.var, 0.0)))

    def state_dict(self) -> dict[str, dict[str, float | int]]:
        """Serialize per-environment running statistics to plain Python dicts."""
        return {
            env_id: {"count": s.count, "mean": s.mean, "var": s.var}
            for env_id, s in self._env_stats.items()
        }

    def load_state_dict(self, state: dict[str, dict[str, float | int]]) -> None:
        """Restore per-environment running statistics from ``state_dict()``."""
        if not isinstance(state, dict):
            raise TypeError(f"state must be a dict, got {type(state).__name__}")
        restored: dict[str, _RunningEnvStats] = {}
        for env_id, payload in state.items():
            key = validate_non_empty_str(env_id, "env_id")
            if not isinstance(payload, dict):
                raise TypeError(f"state[{key!r}] must be a dict")
            cnt_raw = payload.get("count")
            if isinstance(cnt_raw, bool) or not isinstance(cnt_raw, int) or cnt_raw < 0:
                raise ValueError(f"Invalid count for env_id={key!r}: {cnt_raw!r}")
            mean = validate_finite_float(payload.get("mean"), f"{key}.mean")
            var = validate_finite_float(payload.get("var"), f"{key}.var", min_value=0.0)
            restored[key] = _RunningEnvStats(count=cnt_raw, mean=mean, var=var)
        self._env_stats = restored

    @torch.no_grad()
    def score(
        self,
        pred_latent: torch.Tensor,
        target_next_latent: torch.Tensor,
        target_cur_latent: torch.Tensor,
        *,
        env_id: str,
        update_stats: bool = False,
    ) -> SurpriseScoreResult:
        """Score prediction error, latent delta salience, and z-scored surprise for ``[B, N, D]``."""
        batch_size, num_tokens, latent_dim = _validate_latent_tokens(
            pred_latent, "pred_latent"
        )
        _validate_latent_tokens(target_next_latent, "target_next_latent")
        _validate_latent_tokens(target_cur_latent, "target_cur_latent")

        expected_shape = (batch_size, num_tokens, latent_dim)
        if target_next_latent.shape != expected_shape:
            raise ValueError(
                f"target_next_latent shape {tuple(target_next_latent.shape)} must match "
                f"{expected_shape}"
            )
        if target_cur_latent.shape != expected_shape:
            raise ValueError(
                f"target_cur_latent shape {tuple(target_cur_latent.shape)} must match "
                f"{expected_shape}"
            )
        if (
            target_next_latent.device != pred_latent.device
            or target_cur_latent.device != pred_latent.device
        ):
            raise ValueError(
                "pred_latent, target_next_latent, and target_cur_latent must share the same device"
            )
        env_key = validate_non_empty_str(env_id, "env_id")
        if not isinstance(update_stats, bool):
            raise TypeError(
                f"update_stats must be a bool, got {type(update_stats).__name__}"
            )

        ln_pred = F.layer_norm(pred_latent.detach(), (latent_dim,), eps=1e-5)
        ln_next = F.layer_norm(target_next_latent.detach(), (latent_dim,), eps=1e-5)
        ln_cur = F.layer_norm(target_cur_latent.detach(), (latent_dim,), eps=1e-5)

        pred_error = (
            F.smooth_l1_loss(
                ln_pred, ln_next, reduction="none", beta=self.huber_delta
            )
            .mean(dim=(-2, -1))
            .contiguous()
        )
        latent_delta = (ln_next - ln_cur).abs().mean(dim=(-2, -1)).contiguous()
        salience = latent_delta.clone()

        stats = self._env_stats.get(env_key)
        if stats is None and update_stats:
            stats = _RunningEnvStats()
            self._env_stats[env_key] = stats

        err_vals = [float(v) for v in pred_error.detach().cpu().tolist()]
        if update_stats and stats is not None:
            alpha = 1.0 - self.ema_decay
            for err in err_vals:
                if stats.count == 0:
                    stats.mean = err
                    stats.var = 0.0
                    stats.count = 1
                else:
                    diff = err - stats.mean
                    stats.mean = self.ema_decay * stats.mean + alpha * err
                    stats.var = self.ema_decay * stats.var + alpha * (diff * diff)
                    stats.count += 1

        if stats is None or stats.count < 2:
            surprise_vals = [0.0] * batch_size
        else:
            denom = max(math.sqrt(max(stats.var, 0.0)), self.eps)
            surprise_vals = [
                max(-self.clip_z, min(self.clip_z, (err - stats.mean) / denom))
                for err in err_vals
            ]

        surprise = torch.tensor(
            surprise_vals, dtype=torch.float32, device=pred_latent.device
        )
        return SurpriseScoreResult(
            pred_error=pred_error,
            latent_delta=latent_delta,
            surprise=surprise,
            salience=salience,
        )
