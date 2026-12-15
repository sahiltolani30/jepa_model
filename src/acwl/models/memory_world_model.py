"""Memory-augmented JEPA world model with Mode-1 frozen backbone and k=0 retrieval."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any, Literal

import torch
from torch import nn

from acwl.memory.keys import project_spatial_key
from acwl.memory.ops import validate_int
from acwl.memory.retriever import (
    MemoryQueryMetadata,
    MemoryRetriever,
    RetrievedMemoryBatch,
)
from acwl.models.memory_bridge import MemoryConditionedBridge
from acwl.models.world_model import WorldModel, _extract_hw, _validate_ema_decay

_ALLOWED_EVAL_MODES = (
    "normal",
    "zeroed_bridge",
    "retrieval_shuffled",
    "action_mismatch",
    "random_retrieval",
    "irrelevant_state",
    "memory_content_permutation",
)


@dataclass(frozen=True)
class MemoryWorldModelOutput:
    """Outputs of ``MemoryAugmentedWorldModel`` compatible with M2 losses and diagnostics."""

    z_context: torch.Tensor
    pred_latents: torch.Tensor
    target_latents: torch.Tensor | None
    action_embeds: torch.Tensor
    pred_latents_base: torch.Tensor
    gate_values: torch.Tensor
    retrieval_hit_mask: torch.Tensor
    max_similarity: torch.Tensor
    retrieved_k0: RetrievedMemoryBatch | None


class MemoryAugmentedWorldModel(nn.Module):
    """Mode-1 frozen-backbone M2 ``WorldModel`` augmented with ``k=0`` episodic memory."""

    def __init__(
        self,
        base_model: WorldModel,
        bridge: MemoryConditionedBridge,
        retriever: MemoryRetriever | None = None,
        *,
        key_grid_size: Literal[2, 4] = 2,
        value_grid_size: int = 2,
        freeze_base_model: bool = True,
        retrieval_scope: Literal["k0_only"] = "k0_only",
    ) -> None:
        super().__init__()
        if not isinstance(base_model, WorldModel):
            raise TypeError(
                f"base_model must be a WorldModel, got {type(base_model).__name__}"
            )
        if not isinstance(bridge, MemoryConditionedBridge):
            raise TypeError(
                f"bridge must be a MemoryConditionedBridge, got {type(bridge).__name__}"
            )
        if retriever is not None and not isinstance(retriever, MemoryRetriever):
            raise TypeError(
                f"retriever must be a MemoryRetriever or None, got {type(retriever).__name__}"
            )
        if not isinstance(freeze_base_model, bool):
            raise TypeError(
                f"freeze_base_model must be a bool, got {type(freeze_base_model).__name__}"
            )
        if not freeze_base_model:
            raise NotImplementedError(
                "M3 Phase A operates strictly in Mode-1 (freeze_base_model=True)"
            )
        if retrieval_scope != "k0_only":
            raise ValueError(
                f"M3 Phase A only supports retrieval_scope='k0_only', got {retrieval_scope!r}"
            )

        g_k = validate_int(key_grid_size, "key_grid_size")
        if g_k not in (2, 4):
            raise ValueError(f"key_grid_size must be 2 or 4, got {g_k}")
        g_v = validate_int(value_grid_size, "value_grid_size", min_value=1)

        if bridge.latent_dim != base_model.latent_dim:
            raise ValueError(
                f"bridge.latent_dim ({bridge.latent_dim}) must match "
                f"base_model.latent_dim ({base_model.latent_dim})"
            )
        if bridge.num_mem_tokens != g_v * g_v:
            raise ValueError(
                f"bridge.num_mem_tokens ({bridge.num_mem_tokens}) must equal "
                f"value_grid_size^2 ({g_v * g_v})"
            )

        if retriever is not None:
            if retriever.retrieval_scope != "k0_only":
                raise ValueError(
                    f"retriever.retrieval_scope must be 'k0_only', got {retriever.retrieval_scope!r}"
                )
            store = retriever.store
            if store.latent_dim != base_model.latent_dim:
                raise ValueError(
                    f"retriever.store.latent_dim ({store.latent_dim}) must match "
                    f"base_model.latent_dim ({base_model.latent_dim})"
                )
            if store.key_grid_size != g_k:
                raise ValueError(
                    f"retriever.store.key_grid_size ({store.key_grid_size}) must match "
                    f"key_grid_size ({g_k})"
                )
            if store.value_grid_size != g_v:
                raise ValueError(
                    f"retriever.store.value_grid_size ({store.value_grid_size}) must match "
                    f"value_grid_size ({g_v})"
                )
            if store.num_actions != base_model.num_actions:
                raise ValueError(
                    f"retriever.store.num_actions ({store.num_actions}) must match "
                    f"base_model.num_actions ({base_model.num_actions})"
                )

        self.base_model = base_model
        self.bridge = bridge
        self.retriever = retriever

        self.num_actions: int = base_model.num_actions
        self.latent_dim: int = base_model.latent_dim
        self.key_grid_size: Literal[2, 4] = g_k  # type: ignore[assignment]
        self.value_grid_size: int = g_v
        self.freeze_base_model: bool = True
        self.retrieval_scope: Literal["k0_only"] = "k0_only"

        self.base_model.requires_grad_(False)
        self.base_model.eval()

    def train(self, mode: bool = True) -> MemoryAugmentedWorldModel:
        """Set training mode for ``bridge`` while keeping ``base_model`` frozen and eval."""
        if not isinstance(mode, bool):
            raise TypeError(f"mode must be a bool, got {type(mode).__name__}")
        super().train(mode)
        self.base_model.eval()
        self.base_model.requires_grad_(False)
        self.bridge.train(mode)
        return self

    def online_parameters(self) -> list[nn.Parameter]:
        """Return trainable Mode-1 parameters (strictly ``bridge.parameters()``)."""
        return list(self.bridge.parameters())

    def ema_update(self, decay: float = 0.99) -> float:
        """Mode-1 no-op EMA update: ``target_encoder`` stays frozen with ``0.0`` drift."""
        _validate_ema_decay(decay)
        return 0.0

    def assert_target_isolated(self) -> None:
        """Verify ``base_model`` and ``target_encoder`` remain frozen, eval, and grad-free."""
        self.base_model.assert_target_isolated()
        if self.base_model.training:
            raise AssertionError("base_model must remain in eval() mode in Mode 1")
        for name, param in self.base_model.named_parameters():
            if param.requires_grad:
                raise AssertionError(
                    f"base_model parameter {name!r} must have requires_grad=False"
                )
            if param.grad is not None:
                raise AssertionError(
                    f"base_model parameter {name!r} must have grad=None"
                )

    def forward(
        self,
        context_obs_hwc: torch.Tensor,
        rollout_actions: torch.Tensor,
        target_obs_hwc: torch.Tensor | None = None,
        context_actions: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        *,
        action_repeats: torch.Tensor | None = None,
        query_meta: MemoryQueryMetadata | None = None,
        eval_mode: Literal[
            "normal",
            "zeroed_bridge",
            "retrieval_shuffled",
            "action_mismatch",
            "random_retrieval",
            "irrelevant_state",
            "memory_content_permutation",
        ] = "normal",
        eval_seed: int = 0,
    ) -> MemoryWorldModelOutput:
        """Run Mode-1 frozen encoding, ``k=0`` episodic retrieval, bridge residual, and rollout."""
        if not isinstance(eval_mode, str) or eval_mode not in _ALLOWED_EVAL_MODES:
            raise ValueError(
                f"eval_mode must be one of {_ALLOWED_EVAL_MODES}, got {eval_mode!r}"
            )
        if self.training and eval_mode != "normal":
            raise RuntimeError(
                f"eval_mode={eval_mode!r} is forbidden while model.training is True"
            )
        seed = validate_int(eval_seed, "eval_seed")

        h_img, w_img = _extract_hw(context_obs_hwc)
        grid_shape = self.base_model.online_encoder.grid_shape(h_img, w_img)

        if context_obs_hwc.ndim == 4:
            batch_size = int(context_obs_hwc.shape[0])
            context_len = 1
            last_context_frame = context_obs_hwc
        else:
            batch_size = int(context_obs_hwc.shape[0])
            context_len = int(context_obs_hwc.shape[1])
            if batch_size <= 0 or context_len <= 0:
                raise ValueError(
                    f"context_obs_hwc batch and context dims must be positive, got {tuple(context_obs_hwc.shape)}"
                )
            last_context_frame = context_obs_hwc[:, -1]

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
            if not bool(context_mask[:, -1].all().item()):
                raise ValueError(
                    "context_mask[:, -1] must be all True for mandatory anchor frame o_t"
                )

        if not isinstance(rollout_actions, torch.Tensor):
            raise TypeError(
                f"rollout_actions must be a torch.Tensor, got {type(rollout_actions).__name__}"
            )
        if rollout_actions.ndim != 2 or rollout_actions.shape[0] != batch_size:
            raise ValueError(
                f"rollout_actions must have shape [B={batch_size}, H], got {tuple(rollout_actions.shape)}"
            )
        horizon = int(rollout_actions.shape[1])
        if horizon <= 0:
            raise ValueError(f"rollout_actions horizon H must be >= 1, got {horizon}")

        if action_repeats is None:
            repeats = torch.ones(
                (batch_size, horizon), dtype=torch.int64, device=rollout_actions.device
            )
        else:
            if not isinstance(action_repeats, torch.Tensor):
                raise TypeError(
                    f"action_repeats must be a torch.Tensor, got {type(action_repeats).__name__}"
                )
            if action_repeats.dtype != torch.int64:
                raise TypeError(
                    f"action_repeats must have dtype torch.int64, got {action_repeats.dtype}"
                )
            if action_repeats.shape != (batch_size, horizon):
                raise ValueError(
                    f"action_repeats shape {tuple(action_repeats.shape)} must match {(batch_size, horizon)}"
                )
            if action_repeats.device != rollout_actions.device:
                raise ValueError(
                    f"action_repeats device ({action_repeats.device}) must match "
                    f"rollout_actions device ({rollout_actions.device})"
                )
            if not bool((action_repeats >= 1).all().item()):
                raise ValueError("action_repeats must all be >= 1")
            repeats = action_repeats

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

        if self.retriever is not None and query_meta is None and eval_mode != "zeroed_bridge":
            raise ValueError(
                "query_meta is required when retriever is set and eval_mode != 'zeroed_bridge'"
            )

        self.base_model.eval()
        with torch.no_grad():
            z_context = self.base_model.encode_context(
                context_obs_hwc,
                context_actions=context_actions,
                context_mask=context_mask,
            ).detach()
            action_embeds = self.base_model.action_encoder(
                rollout_actions, valid_mask=action_mask
            ).detach()
            target_latents = (
                self.base_model.encode_target(target_obs_hwc)
                if target_obs_hwc is not None
                else None
            )
            pred_latents_base = self.base_model.predictor.rollout(
                z_context, action_embeds, grid_shape=grid_shape
            ).detach()
            z_hat_base_0 = pred_latents_base[:, 0]

        if self.retriever is None or eval_mode == "zeroed_bridge":
            top_m = self.retriever.top_m if self.retriever is not None else 1
            retrieved_k0 = RetrievedMemoryBatch.empty(
                batch_size,
                top_m,
                self.bridge.num_mem_tokens,
                self.latent_dim,
                device=z_context.device,
            )
        else:
            assert query_meta is not None
            with torch.no_grad():
                target_cur_tokens = self.base_model.encode_target(last_context_frame)
                q_0 = project_spatial_key(
                    target_cur_tokens, grid_shape, self.key_grid_size
                )

                override_action_tokens: torch.Tensor | None = None
                override_action_embeds: torch.Tensor | None = None
                if eval_mode == "action_mismatch":
                    if self.num_actions < 2:
                        raise ValueError(
                            "eval_mode='action_mismatch' requires base_model.num_actions >= 2"
                        )
                    cpu_gen = torch.Generator(device="cpu").manual_seed(seed)
                    delta = torch.randint(
                        1,
                        self.num_actions,
                        (batch_size,),
                        generator=cpu_gen,
                        dtype=torch.int64,
                    )
                    wrong_actions = (
                        (rollout_actions[:, 0].detach().cpu().to(torch.int64) + delta)
                        % self.num_actions
                    ).to(device=rollout_actions.device)
                    override_action_tokens = wrong_actions
                    override_action_embeds = self.base_model.action_encoder(
                        wrong_actions
                    ).detach()

                all_action_ids = torch.arange(
                    self.num_actions, dtype=torch.int64, device=rollout_actions.device
                )
                action_embeds_table = self.base_model.action_encoder(
                    all_action_ids
                ).detach()

                if eval_mode == "random_retrieval":
                    store = self.retriever.store
                    train_mask = store.intern_codes_view()[0] == 0
                    train_indices = torch.nonzero(train_mask, as_tuple=False).flatten().cpu()
                    top_m = self.retriever.top_m
                    if train_indices.numel() == 0:
                        retrieved_k0 = RetrievedMemoryBatch.empty(
                            batch_size,
                            top_m,
                            self.bridge.num_mem_tokens,
                            self.latent_dim,
                            device=z_context.device,
                        )
                    else:
                        cpu_gen = torch.Generator(device="cpu").manual_seed(seed)
                        k_take = min(top_m, int(train_indices.numel()))
                        rand_pos = torch.randint(
                            0,
                            int(train_indices.numel()),
                            (batch_size, k_take),
                            generator=cpu_gen,
                            dtype=torch.int64,
                        )
                        sel_idx = train_indices[rand_pos].to(device=z_context.device)
                        if k_take < top_m:
                            pad = torch.full(
                                (batch_size, top_m - k_take),
                                -1,
                                dtype=torch.int64,
                                device=z_context.device,
                            )
                            sel_idx = torch.cat([sel_idx, pad], dim=-1)
                        sel_valid = sel_idx >= 0
                        safe_idx = sel_idx.clamp_min(0)
                        deltas = store.outcome_deltas_view()[safe_idx] * sel_valid.unsqueeze(-1).unsqueeze(-1).to(torch.float32)
                        w_raw = sel_valid.to(torch.float32)
                        weights = w_raw / w_raw.sum(dim=-1, keepdim=True).clamp_min(1.0)
                        q_n = torch.nn.functional.normalize(q_0.detach(), p=2, dim=-1, eps=1e-8)
                        sims = torch.clamp(torch.matmul(q_n, store.state_keys_view().t()), -1.0, 1.0)
                        sel_sims = sims.gather(1, safe_idx)
                        max_sim = torch.where(sel_valid, sel_sims, sel_sims.new_full((), -2.0)).max(dim=-1).values
                        mean_surp = (weights * store.surprise_view()[safe_idx]).sum(dim=-1)
                        retrieved_k0 = RetrievedMemoryBatch(
                            outcome_deltas=deltas,
                            weights=weights,
                            valid_mask=sel_valid,
                            max_similarity=max_sim,
                            mean_surprise=mean_surp,
                            retrieved_indices=sel_idx,
                        )
                elif eval_mode == "irrelevant_state":
                    store = self.retriever.store
                    train_mask = store.intern_codes_view()[0] == 0
                    top_m = self.retriever.top_m
                    if not bool(train_mask.any().item()):
                        retrieved_k0 = RetrievedMemoryBatch.empty(
                            batch_size,
                            top_m,
                            self.bridge.num_mem_tokens,
                            self.latent_dim,
                            device=z_context.device,
                        )
                    else:
                        q_n = torch.nn.functional.normalize(q_0.detach(), p=2, dim=-1, eps=1e-8)
                        sims = torch.clamp(torch.matmul(q_n, store.state_keys_view().t()), -1.0, 1.0)
                        # Pick lowest-similarity train records (least relevant starting states).
                        neg_sims = torch.where(
                            train_mask.unsqueeze(0),
                            -sims,
                            sims.new_full((), -1e9),
                        )
                        k_take = min(top_m, int(train_mask.sum().item()))
                        _, sel_idx = torch.topk(neg_sims, k=k_take, dim=-1)
                        if k_take < top_m:
                            pad = torch.full(
                                (batch_size, top_m - k_take),
                                -1,
                                dtype=torch.int64,
                                device=z_context.device,
                            )
                            sel_idx = torch.cat([sel_idx, pad], dim=-1)
                        sel_valid = sel_idx >= 0
                        safe_idx = sel_idx.clamp_min(0)
                        deltas = store.outcome_deltas_view()[safe_idx] * sel_valid.unsqueeze(-1).unsqueeze(-1).to(torch.float32)
                        w_raw = sel_valid.to(torch.float32)
                        weights = w_raw / w_raw.sum(dim=-1, keepdim=True).clamp_min(1.0)
                        sel_sims = sims.gather(1, safe_idx)
                        max_sim = torch.where(sel_valid, sel_sims, sel_sims.new_full((), -2.0)).max(dim=-1).values
                        mean_surp = (weights * store.surprise_view()[safe_idx]).sum(dim=-1)
                        retrieved_k0 = RetrievedMemoryBatch(
                            outcome_deltas=deltas,
                            weights=weights,
                            valid_mask=sel_valid,
                            max_similarity=max_sim,
                            mean_surprise=mean_surp,
                            retrieved_indices=sel_idx,
                        )
                else:
                    retrieved_k0 = self.retriever.query_step(
                        q_0,
                        rollout_actions[:, 0].to(torch.int64),
                        repeats[:, 0],
                        action_embeds[:, 0].detach(),
                        query_meta,
                        k_step=0,
                        action_embeds_table=action_embeds_table,
                        override_action_tokens=override_action_tokens,
                        override_action_embeds=override_action_embeds,
                        record_hits=False,
                    )

                    if eval_mode == "retrieval_shuffled":
                        cpu_gen = torch.Generator(device="cpu").manual_seed(seed)
                        perm = torch.randperm(batch_size, generator=cpu_gen).to(
                            device=retrieved_k0.outcome_deltas.device
                        )
                        retrieved_k0 = RetrievedMemoryBatch(
                            outcome_deltas=retrieved_k0.outcome_deltas.index_select(0, perm),
                            weights=retrieved_k0.weights.index_select(0, perm),
                            valid_mask=retrieved_k0.valid_mask.index_select(0, perm),
                            max_similarity=retrieved_k0.max_similarity.index_select(0, perm),
                            mean_surprise=retrieved_k0.mean_surprise.index_select(0, perm),
                            retrieved_indices=retrieved_k0.retrieved_indices.index_select(
                                0, perm
                            ),
                        )
                    elif eval_mode == "memory_content_permutation":
                        cpu_gen = torch.Generator(device="cpu").manual_seed(seed)
                        perm = torch.randperm(batch_size, generator=cpu_gen).to(
                            device=retrieved_k0.outcome_deltas.device
                        )
                        if batch_size > 1 and torch.equal(
                            perm, torch.arange(batch_size, device=perm.device)
                        ):
                            perm = torch.roll(perm, shifts=1, dims=0)
                        retrieved_k0 = RetrievedMemoryBatch(
                            outcome_deltas=retrieved_k0.outcome_deltas.index_select(0, perm),
                            weights=retrieved_k0.weights,
                            valid_mask=retrieved_k0.valid_mask,
                            max_similarity=retrieved_k0.max_similarity,
                            mean_surprise=retrieved_k0.mean_surprise,
                            retrieved_indices=retrieved_k0.retrieved_indices,
                        )

        bridge_out = self.bridge(z_hat_base_0, retrieved_k0)
        z_hat_cur = bridge_out.z_hat_mem
        pred_steps = [z_hat_cur]
        for k_step in range(1, horizon):
            z_hat_cur = self.base_model.predictor.step(
                z_hat_cur, action_embeds[:, k_step], grid_shape=grid_shape
            )
            pred_steps.append(z_hat_cur)
        pred_latents = torch.stack(pred_steps, dim=1)

        gate_values = torch.zeros(
            (batch_size, horizon), dtype=torch.float32, device=z_context.device
        )
        gate_values[:, 0] = bridge_out.gate_values

        retrieval_hit_mask = torch.zeros(
            (batch_size, horizon), dtype=torch.bool, device=z_context.device
        )
        retrieval_hit_mask[:, 0] = retrieved_k0.valid_mask.any(dim=-1)

        max_similarity = torch.zeros(
            (batch_size, horizon), dtype=torch.float32, device=z_context.device
        )
        max_similarity[:, 0] = retrieved_k0.max_similarity

        return MemoryWorldModelOutput(
            z_context=z_context,
            pred_latents=pred_latents,
            target_latents=target_latents,
            action_embeds=action_embeds,
            pred_latents_base=pred_latents_base,
            gate_values=gate_values,
            retrieval_hit_mask=retrieval_hit_mask,
            max_similarity=max_similarity,
            retrieved_k0=retrieved_k0,
        )

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        step: int = 0,
        config: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Atomically save ``MemoryAugmentedWorldModel`` architecture metadata and weights."""
        step_int = validate_int(step, "step", min_value=0)
        if not isinstance(overwrite, bool):
            raise TypeError(
                f"overwrite must be a bool, got {type(overwrite).__name__}"
            )
        if config is not None and not isinstance(config, dict):
            raise TypeError(f"config must be a dict or None, got {type(config).__name__}")
        if extra is not None and not isinstance(extra, dict):
            raise TypeError(f"extra must be a dict or None, got {type(extra).__name__}")

        target_path = Path(path)
        if target_path.exists() and not overwrite:
            raise FileExistsError(
                f"Checkpoint already exists at {target_path}; pass overwrite=True to replace it."
            )

        cpu_sd = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        arch_spec = {
            "base_model": {
                "num_actions": self.base_model.num_actions,
                "channels": tuple(self.base_model.online_encoder.channels),
                "latent_dim": self.base_model.latent_dim,
                "predictor_hidden_dim": self.base_model.predictor.hidden_dim,
                "action_embed_dim": self.base_model.action_encoder.embed_dim,
                "max_context_length": self.base_model.context_module.max_context_length,
                "target_grid_size": self.base_model.online_encoder.target_grid_size,
                "action_agnostic": self.base_model.action_agnostic,
                "num_heads": self.base_model.context_module.num_heads,
            },
            "bridge": {
                "latent_dim": self.bridge.latent_dim,
                "num_heads": self.bridge.num_heads,
                "num_mem_tokens": self.bridge.num_mem_tokens,
                "mlp_hidden_dim": self.bridge.mlp_hidden_dim,
            },
            "key_grid_size": self.key_grid_size,
            "value_grid_size": self.value_grid_size,
            "freeze_base_model": self.freeze_base_model,
            "retrieval_scope": self.retrieval_scope,
        }
        payload: dict[str, Any] = {
            "checkpoint_version": 1,
            "step": step_int,
            "arch_spec": arch_spec,
            "state_dict": cpu_sd,
            "config": copy.deepcopy(config) if config is not None else None,
            "extra": copy.deepcopy(extra) if extra is not None else None,
        }

        target_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            dir=str(target_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return target_path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        *,
        retriever: MemoryRetriever | None = None,
        map_location: str | torch.device = "cpu",
    ) -> MemoryAugmentedWorldModel:
        """Load a saved ``MemoryAugmentedWorldModel`` checkpoint with strict validation."""
        ckpt_path = Path(path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"M3 checkpoint not found: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError("M3 checkpoint payload must be a dict")
        if payload.get("checkpoint_version") != 1:
            raise ValueError(
                f"Unsupported M3 checkpoint_version: {payload.get('checkpoint_version')!r}"
            )
        arch = payload.get("arch_spec")
        sd = payload.get("state_dict")
        if not isinstance(arch, dict) or not isinstance(sd, dict):
            raise ValueError("M3 checkpoint missing 'arch_spec' or 'state_dict'")

        base_cfg = arch["base_model"]
        bridge_cfg = arch["bridge"]
        base_model = WorldModel(**base_cfg)
        bridge = MemoryConditionedBridge(**bridge_cfg)
        model = cls(
            base_model=base_model,
            bridge=bridge,
            retriever=retriever,
            key_grid_size=arch["key_grid_size"],
            value_grid_size=arch["value_grid_size"],
            freeze_base_model=arch.get("freeze_base_model", True),
            retrieval_scope=arch.get("retrieval_scope", "k0_only"),
        )
        model.load_state_dict(sd, strict=True)
        model.to(device=map_location)
        model.eval()
        model.base_model.requires_grad_(False)
        model.base_model.eval()
        return model


def load_m2_backbone(
    ckpt_path: str | Path,
    m3_model: MemoryAugmentedWorldModel,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load frozen M2 ``WorldModel`` weights into ``m3_model.base_model`` with strict checks."""
    if not isinstance(m3_model, MemoryAugmentedWorldModel):
        raise TypeError(
            f"m3_model must be a MemoryAugmentedWorldModel, got {type(m3_model).__name__}"
        )
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"M2 checkpoint not found: {path}")

    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or "world_model_state_dict" not in payload:
        raise ValueError(
            "M2 checkpoint must be a dict containing 'world_model_state_dict'"
        )
    wm_sd = payload["world_model_state_dict"]
    if not isinstance(wm_sd, dict):
        raise ValueError("M2 checkpoint 'world_model_state_dict' must be a dict")

    cfg = payload.get("config")
    if isinstance(cfg, dict):
        if "latent_dim" in cfg and int(cfg["latent_dim"]) != m3_model.latent_dim:
            raise ValueError(
                f"M2 checkpoint latent_dim ({cfg['latent_dim']}) != "
                f"m3_model.latent_dim ({m3_model.latent_dim})"
            )
        if "num_actions" in cfg and int(cfg["num_actions"]) != m3_model.num_actions:
            raise ValueError(
                f"M2 checkpoint num_actions ({cfg['num_actions']}) != "
                f"m3_model.num_actions ({m3_model.num_actions})"
            )

    m3_model.base_model.load_state_dict(wm_sd, strict=True)
    m3_model.base_model.requires_grad_(False)
    m3_model.base_model.eval()
    return payload


def validate_m2_checkpoint(
    ckpt_path: str | Path,
    m3_model: MemoryAugmentedWorldModel,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load and verify every tensor, shape, finiteness, and freeze invariant of an M2 checkpoint."""
    path = Path(ckpt_path)
    payload = load_m2_backbone(path, m3_model, map_location=map_location)
    wm_sd = payload["world_model_state_dict"]
    model_sd = m3_model.base_model.state_dict()

    missing = sorted(set(model_sd.keys()) - set(wm_sd.keys()))
    unexpected = sorted(set(wm_sd.keys()) - set(model_sd.keys()))
    all_finite = True
    exact_match = len(missing) == 0 and len(unexpected) == 0
    for key, expected_tensor in model_sd.items():
        loaded_tensor = wm_sd[key].to(device=expected_tensor.device)
        if tuple(loaded_tensor.shape) != tuple(expected_tensor.shape):
            raise ValueError(
                f"Shape mismatch for {key}: checkpoint {tuple(loaded_tensor.shape)} != model {tuple(expected_tensor.shape)}"
            )
        if loaded_tensor.is_floating_point() and not bool(torch.isfinite(loaded_tensor).all().item()):
            all_finite = False
        if not torch.equal(loaded_tensor, expected_tensor):
            exact_match = False

    if not all_finite:
        raise ValueError(f"M2 checkpoint at {path} contains non-finite tensors")
    if not exact_match:
        raise RuntimeError(f"Loaded base_model parameters do not match checkpoint at {path}")

    frozen = all(not p.requires_grad for p in m3_model.base_model.parameters())
    eval_mode = not m3_model.base_model.training
    if not frozen or not eval_mode:
        raise RuntimeError(
            f"base_model must be frozen (requires_grad=False) and eval(), got frozen={frozen}, eval={eval_mode}"
        )

    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "checkpoint_path": str(path),
        "sha256": sha256,
        "step": int(payload.get("step", 0)),
        "tensor_count": len(model_sd),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "all_finite": all_finite,
        "exact_param_match": exact_match,
        "base_model_frozen": frozen,
        "base_model_eval_mode": eval_mode,
        "config": payload.get("config"),
    }
