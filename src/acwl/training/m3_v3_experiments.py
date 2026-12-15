"""M3 Validation V3: retrieval causality, action-outcome understanding, and surprise capacity."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from acwl.config import M3ExperimentConfig
from acwl.contracts.types import ActionSpaceSpec
from acwl.data.storage import EpisodeKey
from acwl.memory.episodic import EpisodicMemoryStore
from acwl.memory.keys import compute_outcome_delta, project_spatial_key
from acwl.memory.ops import canonical_device
from acwl.memory.retriever import MemoryRetriever
from acwl.memory.surprise import SurpriseScorer
from acwl.models.memory_world_model import MemoryAugmentedWorldModel
from acwl.models.world_model import WorldModel, _extract_hw
from acwl.seeding import seed_everything
from acwl.training.losses import compute_horizon_weights
from acwl.training.m3_dataset import M3ReplaySampler
from acwl.training.m3_experiment import (
    _build_bridge,
    _build_optimizer,
    _build_trainer_config,
    _make_retriever,
    _sanitize_json_obj,
)
from acwl.training.m3_trainer import M3Trainer, _forward_1step_latents
from acwl.training.m3_v2_analysis import _t_cdf_approx, _t_crit_95


V3_CAUSALITY_CONDITIONS: tuple[tuple[str, str], ...] = (
    ("no_memory", "zeroed_bridge"),
    ("zeroed_memory_bridge", "zeroed_bridge"),
    ("correct_retrieval", "normal"),
    ("random_retrieval", "random_retrieval"),
    ("shuffled_retrieval", "retrieval_shuffled"),
    ("action_mismatch_retrieval", "action_mismatch"),
    ("irrelevant_state_retrieval", "irrelevant_state"),
    ("memory_content_permutation", "memory_content_permutation"),
)


def _layer_norm_huber(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    normalize_features: bool = True,
    huber_delta: float = 1.0,
) -> torch.Tensor:
    """Compute per-sample [B] Huber loss matching ``compute_world_model_loss`` 1:1."""
    p = pred
    t = target.detach()
    if normalize_features:
        feat_dim = int(p.shape[-1])
        p = F.layer_norm(p, (feat_dim,))
        t = F.layer_norm(t, (feat_dim,))
    return F.smooth_l1_loss(p, t, reduction="none", beta=huber_delta).mean(dim=(-2, -1))


def holm_bonferroni_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down family-wise error adjustment."""
    valid = [(k, float(v)) for k, v in p_values.items() if math.isfinite(float(v))]
    m = len(valid)
    if m == 0:
        return {k: float("nan") for k in p_values}
    valid.sort(key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p_raw) in enumerate(valid):
        adj = min(1.0, p_raw * float(m - rank))
        running_max = max(running_max, adj)
        adjusted[key] = running_max
    for key in p_values:
        if key not in adjusted:
            adjusted[key] = float("nan")
    return adjusted


@torch.no_grad()
def evaluate_action_outcome_understanding(
    model: WorldModel | MemoryAugmentedWorldModel,
    eval_sampler: Any,
    *,
    action_names: Sequence[str],
    anchor_step_by_episode: Mapping[EpisodeKey, int] | None = None,
    starting_state_id_by_episode: Mapping[EpisodeKey, str] | None = None,
    batch_size: int = 32,
    eval_seed: int = 0,
    normalize_features: bool = True,
    huber_delta: float = 1.0,
    mode: str = "normal",
    diff_threshold: float = 1e-6,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Evaluate counterfactual action-outcome discrimination separating static vs state-changing."""
    dev = canonical_device(device)
    eff_anchors = (
        anchor_step_by_episode
        if anchor_step_by_episode is not None
        else getattr(eval_sampler, "anchor_step_by_episode", None)
    )
    eff_sids = (
        starting_state_id_by_episode
        if starting_state_id_by_episode is not None
        else getattr(eval_sampler, "starting_state_id_by_episode", None)
    )
    if not eff_anchors or not eff_sids:
        return {
            "available": False,
            "state_changing_loss": float("nan"),
            "state_changing_count": 0,
            "static_loss": float("nan"),
            "static_count": 0,
            "pairwise_discrimination_acc": float("nan"),
            "pairwise_count": 0,
            "pairwise_chance": 0.5,
            "dedup_top1_acc": float("nan"),
            "dedup_top2_acc": float("nan"),
            "dedup_chance": float("nan"),
            "dedup_probes": 0,
            "per_action": {},
            "per_state": {},
        }

    was_training = model.training
    model.eval()
    # grouped[s_id][act] = (pred_0, tgt_0, target_obs_0, last_ctx_obs, ctx_obs, ctx_mask, ctx_act)
    grouped: dict[str, dict[int, tuple[torch.Tensor, ...]]] = {}
    try:
        for batch in eval_sampler.iter_batches(batch_size, shuffle=False):
            batch_dev = batch.to(dev)
            pred_0, tgt_0 = _forward_1step_latents(
                model, batch_dev, mode=mode, eval_seed=eval_seed
            )
            valid_cpu = batch_dev.valid_mask[:, 0].detach().cpu().tolist()
            actions_cpu = batch_dev.rollout_actions[:, 0].detach().cpu().tolist()
            step0_cpu = batch_dev.step_ids[:, 0].detach().cpu().tolist()
            for i, ep_key in enumerate(batch_dev.episode_keys):
                if not valid_cpu[i]:
                    continue
                anc = eff_anchors.get(ep_key)
                s_id = eff_sids.get(ep_key)
                if anc is None or s_id is None or int(step0_cpu[i]) != int(anc):
                    continue
                act = int(actions_cpu[i])
                grouped.setdefault(s_id, {})[act] = (
                    pred_0[i].detach().cpu(),
                    tgt_0[i].detach().cpu(),
                    batch_dev.target_obs[i, 0].detach().cpu(),
                    batch_dev.context_obs[i, -1].detach().cpu(),
                    batch_dev.context_obs[i].detach().cpu(),
                    batch_dev.context_mask[i].detach().cpu(),
                    batch_dev.context_actions[i].detach().cpu(),
                )
    finally:
        model.train(was_training)

    sc_losses: list[float] = []
    st_losses: list[float] = []
    pair_hits = 0
    pair_total = 0
    dedup_top1_hits = 0
    dedup_top2_hits = 0
    dedup_probes = 0
    dedup_chance_sum = 0.0

    per_act_losses: dict[int, list[float]] = {a: [] for a in range(len(action_names))}
    per_act_pair_hits: dict[int, int] = {a: 0 for a in range(len(action_names))}
    per_act_pair_total: dict[int, int] = {a: 0 for a in range(len(action_names))}
    per_state: dict[str, dict[str, float]] = {}

    for s_id in sorted(grouped.keys()):
        acts_map = grouped[s_id]
        act_keys = sorted(acts_map.keys())
        if not act_keys:
            continue

        # Verify identical starting context across all branches for this starting state.
        ref_obs, ref_mask, ref_cact = acts_map[act_keys[0]][4:7]
        valid_cact = ref_mask[:-1] & ref_mask[1:] if ref_cact.numel() > 0 else None
        for a in act_keys[1:]:
            c_obs, c_mask, c_act = acts_map[a][4:7]
            if not torch.equal(c_mask, ref_mask) or not torch.equal(c_obs[c_mask], ref_obs[ref_mask]):
                raise ValueError(f"Inconsistent starting context for {s_id!r}")
            if valid_cact is not None and bool(valid_cact.any().item()):
                if not torch.equal(c_act[valid_cact], ref_cact[valid_cact]):
                    raise ValueError(f"Inconsistent starting context_actions for {s_id!r}")

        s_sc_losses: list[float] = []
        s_st_losses: list[float] = []
        for a in act_keys:
            pred_a, tgt_a, tgt_obs_a, cur_obs_a = acts_map[a][:4]
            l_val = float(
                _layer_norm_huber(
                    pred_a.unsqueeze(0),
                    tgt_a.unsqueeze(0),
                    normalize_features=normalize_features,
                    huber_delta=huber_delta,
                ).item()
            )
            per_act_losses.setdefault(a, []).append(l_val)
            changed = float((tgt_obs_a - cur_obs_a).abs().max().item()) > diff_threshold
            if changed:
                sc_losses.append(l_val)
                s_sc_losses.append(l_val)
            else:
                st_losses.append(l_val)
                s_st_losses.append(l_val)

        # Pairwise unique-outcome discrimination (chance = 0.50)
        s_pair_hits = 0
        s_pair_total = 0
        for a_i in act_keys:
            for a_j in act_keys:
                if a_i == a_j:
                    continue
                obs_i = acts_map[a_i][2]
                obs_j = acts_map[a_j][2]
                if float((obs_i - obs_j).abs().max().item()) <= diff_threshold:
                    continue
                pred_i = acts_map[a_i][0].unsqueeze(0)
                tgt_i = acts_map[a_i][1].unsqueeze(0)
                tgt_j = acts_map[a_j][1].unsqueeze(0)
                d_ii = float(_layer_norm_huber(pred_i, tgt_i, normalize_features=normalize_features, huber_delta=huber_delta).item())
                d_ij = float(_layer_norm_huber(pred_i, tgt_j, normalize_features=normalize_features, huber_delta=huber_delta).item())
                hit = int(d_ii < d_ij)
                pair_hits += hit
                pair_total += 1
                s_pair_hits += hit
                s_pair_total += 1
                per_act_pair_hits[a_i] = per_act_pair_hits.get(a_i, 0) + hit
                per_act_pair_total[a_i] = per_act_pair_total.get(a_i, 0) + 1

        # Deduplicated unique-outcome cluster ranking (no tied targets!)
        unique_reps: list[int] = []
        for a in act_keys:
            obs_a = acts_map[a][2]
            if not any(
                float((obs_a - acts_map[rep][2]).abs().max().item()) <= diff_threshold
                for rep in unique_reps
            ):
                unique_reps.append(a)

        s_dedup_hits = 0
        s_dedup_probes = 0
        if len(unique_reps) >= 2:
            tgt_stack = torch.stack([acts_map[r][1] for r in unique_reps], dim=0)
            n_u = len(unique_reps)
            for idx_r, rep in enumerate(unique_reps):
                pred_r = acts_map[rep][0].unsqueeze(0).expand_as(tgt_stack)
                dists = _layer_norm_huber(
                    pred_r, tgt_stack, normalize_features=normalize_features, huber_delta=huber_delta
                )
                order = torch.argsort(dists, descending=False, stable=True).tolist()
                if order[0] == idx_r:
                    dedup_top1_hits += 1
                    s_dedup_hits += 1
                if idx_r in order[: min(2, n_u)]:
                    dedup_top2_hits += 1
                dedup_probes += 1
                s_dedup_probes += 1
                dedup_chance_sum += 1.0 / float(n_u)

        per_state[s_id] = {
            "state_changing_loss": float(np.mean(s_sc_losses)) if s_sc_losses else float("nan"),
            "static_loss": float(np.mean(s_st_losses)) if s_st_losses else float("nan"),
            "pairwise_acc": float(s_pair_hits) / float(s_pair_total) if s_pair_total > 0 else float("nan"),
            "dedup_top1_acc": float(s_dedup_hits) / float(s_dedup_probes) if s_dedup_probes > 0 else float("nan"),
            "n_distinct_outcomes": float(len(unique_reps)),
        }

    per_action: dict[str, dict[str, float]] = {}
    for idx_a, name in enumerate(action_names):
        al = per_act_losses.get(idx_a, [])
        pt = per_act_pair_total.get(idx_a, 0)
        ph = per_act_pair_hits.get(idx_a, 0)
        per_action[str(name)] = {
            "loss": float(np.mean(al)) if al else float("nan"),
            "count": float(len(al)),
            "pairwise_acc": float(ph) / float(pt) if pt > 0 else float("nan"),
            "pairwise_count": float(pt),
        }

    return {
        "available": pair_total > 0 or dedup_probes > 0,
        "state_changing_loss": float(np.mean(sc_losses)) if sc_losses else float("nan"),
        "state_changing_count": len(sc_losses),
        "static_loss": float(np.mean(st_losses)) if st_losses else float("nan"),
        "static_count": len(st_losses),
        "pairwise_discrimination_acc": float(pair_hits) / float(pair_total) if pair_total > 0 else float("nan"),
        "pairwise_count": pair_total,
        "pairwise_chance": 0.5 if pair_total > 0 else float("nan"),
        "dedup_top1_acc": float(dedup_top1_hits) / float(dedup_probes) if dedup_probes > 0 else float("nan"),
        "dedup_top2_acc": float(dedup_top2_hits) / float(dedup_probes) if dedup_probes > 0 else float("nan"),
        "dedup_chance": dedup_chance_sum / float(dedup_probes) if dedup_probes > 0 else float("nan"),
        "dedup_probes": dedup_probes,
        "per_action": per_action,
        "per_state": per_state,
    }


@torch.no_grad()
def evaluate_per_starting_state_v3(
    model: WorldModel | MemoryAugmentedWorldModel,
    eval_sampler: Any,
    *,
    starting_state_id_by_episode: Mapping[EpisodeKey, str],
    horizon_weights: Sequence[float] | None = None,
    huber_delta: float = 1.0,
    normalize_features: bool = True,
    one_step_weight: float = 0.5,
    mode: str = "normal",
    eval_seed: int = 0,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> dict[str, dict[str, float]]:
    """Compute per-``starting_state_id`` test metrics matching ``compute_world_model_loss`` 1:1."""
    dev = canonical_device(device)
    was_training = model.training
    model.eval()
    acc: dict[str, dict[str, Any]] = {}
    try:
        for batch in eval_sampler.iter_batches(batch_size, shuffle=False):
            batch_dev = batch.to(dev)
            ctx_actions = batch_dev.context_actions if batch_dev.context_actions.shape[1] > 0 else None
            if isinstance(model, MemoryAugmentedWorldModel):
                out = model(
                    context_obs_hwc=batch_dev.context_obs,
                    rollout_actions=batch_dev.rollout_actions,
                    target_obs_hwc=batch_dev.target_obs,
                    context_actions=ctx_actions,
                    context_mask=batch_dev.context_mask,
                    action_mask=batch_dev.valid_mask,
                    action_repeats=batch_dev.action_repeats,
                    query_meta=batch_dev.to_query_metadata(for_training=False),
                    eval_mode=mode,  # type: ignore[arg-type]
                    eval_seed=eval_seed,
                )
                hit_0 = out.retrieval_hit_mask[:, 0].detach().cpu()
                gate_0 = out.gate_values[:, 0].abs().detach().cpu()
                corr_0 = (out.pred_latents[:, 0] - out.pred_latents_base[:, 0]).norm(p=2, dim=-1).mean(dim=-1).detach().cpu()
                sim_0 = out.max_similarity[:, 0].detach().cpu()
            else:
                out = model(
                    context_obs_hwc=batch_dev.context_obs,
                    rollout_actions=batch_dev.rollout_actions,
                    target_obs_hwc=batch_dev.target_obs,
                    context_actions=ctx_actions,
                    context_mask=batch_dev.context_mask,
                    action_mask=batch_dev.valid_mask,
                )
                bsz = int(batch_dev.context_obs.shape[0])
                hit_0 = torch.zeros((bsz,), dtype=torch.bool)
                gate_0 = torch.zeros((bsz,), dtype=torch.float32)
                corr_0 = torch.zeros((bsz,), dtype=torch.float32)
                sim_0 = torch.zeros((bsz,), dtype=torch.float32)

            assert out.target_latents is not None
            horizon = int(batch_dev.target_obs.shape[1])
            w_h = compute_horizon_weights(horizon, horizon_weights).to(dev)
            pred = out.pred_latents
            tgt = out.target_latents.detach()
            if normalize_features:
                feat_dim = int(pred.shape[-1])
                pred = F.layer_norm(pred, (feat_dim,))
                tgt = F.layer_norm(tgt, (feat_dim,))
            per_step = F.smooth_l1_loss(pred, tgt, reduction="none", beta=huber_delta).mean(dim=(-2, -1))
            valid_f = batch_dev.valid_mask.to(dtype=torch.float32)
            row_w_sum = (valid_f * w_h.unsqueeze(0)).sum(dim=-1).clamp_min(1e-8)
            row_pred = (per_step * valid_f * w_h.unsqueeze(0)).sum(dim=-1) / row_w_sum
            row_h1 = per_step[:, 0]
            row_tot = row_pred + one_step_weight * row_h1
            valid0_cpu = batch_dev.valid_mask[:, 0].detach().cpu().tolist()

            for i, ep_key in enumerate(batch_dev.episode_keys):
                if not valid0_cpu[i]:
                    continue
                s_id = starting_state_id_by_episode.get(ep_key)
                if s_id is None:
                    continue
                st = acc.setdefault(
                    s_id,
                    {"loss": 0.0, "h1": 0.0, "cnt": 0, "hit": 0.0, "gate": 0.0, "corr": 0.0, "sim": 0.0, "sim_cnt": 0},
                )
                st["loss"] += float(row_tot[i].item())
                st["h1"] += float(row_h1[i].item())
                st["cnt"] += 1
                st["hit"] += float(bool(hit_0[i].item()))
                st["gate"] += float(gate_0[i].item())
                st["corr"] += float(corr_0[i].item())
                if bool(hit_0[i].item()):
                    st["sim"] += float(sim_0[i].item())
                    st["sim_cnt"] += 1
    finally:
        model.train(was_training)

    out_map: dict[str, dict[str, float]] = {}
    for s_id, st in sorted(acc.items()):
        n = max(1, int(st["cnt"]))
        out_map[s_id] = {
            "loss": st["loss"] / float(n),
            "h1_loss": st["h1"] / float(n),
            "num_windows": float(st["cnt"]),
            "retrieval_hit_rate": st["hit"] / float(n),
            "gate_activation_mean": st["gate"] / float(n),
            "correction_magnitude": st["corr"] / float(n),
            "mean_top1_sim": st["sim"] / float(st["sim_cnt"]) if st["sim_cnt"] > 0 else 0.0,
        }
    return out_map


def compute_paired_v3_statistics(
    per_state_by_cond: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    reference_cond: str = "correct_retrieval",
    metric: str = "loss",
) -> dict[str, dict[str, float]]:
    """Paired inference (mean_diff, 95% CI, Cohen's d_z, raw p, Holm-Bonferroni p) across starting states."""
    ref_map = per_state_by_cond.get(reference_cond, {})
    raw_stats: dict[str, dict[str, float]] = {}
    raw_pvals: dict[str, float] = {}
    for cond_b, map_b in sorted(per_state_by_cond.items()):
        if cond_b == reference_cond:
            continue
        label = f"{reference_cond}_minus_{cond_b}"
        common = sorted(set(ref_map.keys()) & set(map_b.keys()))
        diffs = np.asarray(
            [float(ref_map[s][metric]) - float(map_b[s][metric]) for s in common],
            dtype=np.float64,
        )
        diffs = diffs[np.isfinite(diffs)]
        n = int(diffs.size)
        if n < 2:
            raw_stats[label] = {
                "n_states": float(n),
                "mean_diff": float(np.mean(diffs)) if n == 1 else float("nan"),
                "std_diff": float("nan"),
                "ci95_low": float("nan"),
                "ci95_high": float("nan"),
                "cohens_dz": float("nan"),
                "p_value": float("nan"),
            }
            raw_pvals[label] = float("nan")
            continue
        mean_d = float(np.mean(diffs))
        std_d = float(np.std(diffs, ddof=1))
        se = std_d / math.sqrt(float(n))
        t_crit = _t_crit_95(n - 1)
        if se > 0.0:
            t_stat = mean_d / se
            p_val = _t_cdf_approx(t_stat, n - 1)
            dz = mean_d / std_d
        else:
            p_val = 1.0 if mean_d == 0.0 else 0.0
            dz = 0.0
        raw_stats[label] = {
            "n_states": float(n),
            "mean_diff": mean_d,
            "std_diff": std_d,
            "ci95_low": mean_d - t_crit * se,
            "ci95_high": mean_d + t_crit * se,
            "cohens_dz": dz,
            "p_value": p_val,
        }
        raw_pvals[label] = p_val

    adj_p = holm_bonferroni_adjust(raw_pvals)
    for label in raw_stats:
        raw_stats[label]["p_holm"] = adj_p[label]
    return raw_stats


@torch.no_grad()
def populate_store_with_policy(
    base_model: WorldModel,
    train_sampler: M3ReplaySampler,
    episodic_store: EpisodicMemoryStore,
    *,
    policy: Literal["uniform", "surprise_prioritized", "random_admission", "diversity_aware"],
    admission_prob: float = 0.45,
    seed: int = 42,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> dict[str, int]:
    """Populate ``episodic_store`` under one of 4 controlled admission/retention policies."""
    dev = canonical_device(device)
    was_training = base_model.training
    base_model.eval()
    rng = np.random.default_rng(seed)
    scorer = (
        SurpriseScorer(huber_delta=1.0, ema_decay=0.99, clip_z=10.0, eps=1e-6)
        if policy == "surprise_prioritized"
        else None
    )
    accounting = {
        "proposed": 0,
        "inserted": 0,
        "merged": 0,
        "rejected_duplicate": 0,
        "skipped_admission": 0,
        "evicted": 0,
        "retained": 0,
        "unique_starting_states": 0,
        "unique_actions": 0,
        "unique_outcomes": 0,
    }
    try:
        for batch in train_sampler.iter_batches(batch_size, shuffle=False):
            batch_dev = batch.to(dev)
            h_img, w_img = _extract_hw(batch_dev.context_obs)
            grid_shape = base_model.online_encoder.grid_shape(h_img, w_img)
            target_cur = base_model.encode_target(batch_dev.context_obs[:, -1])
            target_next = base_model.encode_target(batch_dev.target_obs[:, 0])
            state_keys = project_spatial_key(target_cur, grid_shape, episodic_store.key_grid_size).cpu()
            deltas, _ = compute_outcome_delta(target_cur, target_next, grid_shape, episodic_store.value_grid_size)
            deltas_cpu = deltas.cpu()

            bsz_cur = int(batch_dev.context_obs.shape[0])
            surprises = torch.zeros((bsz_cur,), dtype=torch.float32)
            pred_errors = torch.zeros((bsz_cur,), dtype=torch.float32)
            if scorer is not None:
                ctx_actions = batch_dev.context_actions if batch_dev.context_actions.shape[1] > 0 else None
                z_ctx = base_model.encode_context(batch_dev.context_obs, context_actions=ctx_actions, context_mask=batch_dev.context_mask)
                a_emb = base_model.action_encoder(batch_dev.rollout_actions[:, 0], valid_mask=batch_dev.valid_mask[:, 0])
                pred_1 = base_model.predictor.step(z_ctx, a_emb, grid_shape=grid_shape)
                scored = scorer.score(pred_1, target_next, target_cur, env_id=batch_dev.episode_keys[0][0], update_stats=True)
                surprises = scored.surprise.detach().cpu()
                pred_errors = scored.pred_error.detach().cpu()

            valid_cpu = batch_dev.valid_mask[:, 0].detach().cpu().tolist()
            acts_cpu = batch_dev.rollout_actions[:, 0].detach().cpu().tolist()
            reps_cpu = batch_dev.action_repeats[:, 0].detach().cpu().tolist()
            steps_cpu = batch_dev.step_ids[:, 0].detach().cpu().tolist()
            term_cpu = batch_dev.terminated[:, 0].detach().cpu().tolist()
            trunc_cpu = batch_dev.truncated[:, 0].detach().cpu().tolist()

            for i in range(bsz_cur):
                if not valid_cpu[i]:
                    continue
                ep_key = batch_dev.episode_keys[i]
                step_id = int(steps_cpu[i])
                accounting["proposed"] += 1
                if (ep_key, step_id) in episodic_store._seen_transitions:
                    accounting["rejected_duplicate"] += 1
                    continue
                if policy == "random_admission" and float(rng.random()) >= admission_prob:
                    accounting["skipped_admission"] += 1
                    continue

                status = episodic_store.add(
                    env_id=ep_key[0],
                    split_tag="train",
                    episode_key=ep_key,
                    step_id=step_id,
                    starting_state_id=batch_dev.starting_state_ids[i],
                    obs_frame_id=batch_dev.context_obs_frame_ids[i][-1],
                    next_obs_frame_id=batch_dev.target_obs_frame_ids[i][0],
                    state_key=state_keys[i],
                    action_token=int(acts_cpu[i]),
                    action_repeat=int(reps_cpu[i]),
                    outcome_delta_compact=deltas_cpu[i],
                    reward=0.0,
                    terminated=bool(term_cpu[i]),
                    truncated=bool(trunc_cpu[i]),
                    pred_error=float(pred_errors[i].item()),
                    surprise=float(surprises[i].item()),
                    salience=0.0,
                    encoder_step=0,
                    force_insert=(policy == "random_admission"),
                )
                if status == "inserted":
                    accounting["inserted"] += 1
                elif status == "merged":
                    accounting["merged"] += 1
                else:
                    accounting["skipped_admission"] += 1
    finally:
        base_model.train(was_training)

    n = len(episodic_store)
    accounting["evicted"] = int(episodic_store.eviction_count)
    accounting["retained"] = int(n)
    accounting["unique_starting_states"] = len({s for s in episodic_store._starting_state_ids if s is not None})
    accounting["unique_actions"] = len(set(episodic_store._action_tokens_cpu[:n].tolist())) if n > 0 else 0
    accounting["unique_outcomes"] = len(
        {tuple(np.round(row.numpy(), 3).tolist()) for row in episodic_store._outcome_delta_keys[:n]}
    ) if n > 0 else 0
    return accounting


def run_surprise_capacity_v3(
    config: M3ExperimentConfig,
    base_model: WorldModel,
    action_spec: ActionSpaceSpec,
    train_sampler: M3ReplaySampler,
    val_sampler: M3ReplaySampler,
    test_sampler: M3ReplaySampler,
    *,
    key_grid_size: Literal[2, 4],
    sim_floor: float,
    tau_outcome_dedup: float,
    capacities: Sequence[int] = (64, 128),
    eval_seeds: Sequence[int] = (42, 43, 44),
    output_dir: str | Path,
) -> dict[str, Any]:
    """Compare uniform, surprise_prioritized, random_admission, and diversity_aware policies."""
    dev = canonical_device(config.training.device)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    policies: tuple[tuple[Literal["uniform", "surprise_prioritized", "random_admission", "diversity_aware"], float, float], ...] = (
        ("uniform", config.memory.diversity_fraction, config.memory.tau_insert),
        ("surprise_prioritized", config.memory.diversity_fraction, config.memory.tau_insert),
        ("random_admission", config.memory.diversity_fraction, -1e9),
        ("diversity_aware", 0.75, -1e9),
    )

    for cap in capacities:
        cap_out: dict[str, Any] = {}
        for pol, div_frac, tau_ins in policies:
            per_seed: dict[str, Any] = {}
            for seed in eval_seeds:
                seed_everything(seed)
                store = EpisodicMemoryStore(
                    capacity=int(cap),
                    latent_dim=config.model.latent_dim,
                    key_grid_size=key_grid_size,
                    value_grid_size=config.memory.value_grid_size,
                    num_actions=action_spec.n,
                    allowed_splits=("train",),
                    tau_dedup=config.memory.tau_dedup,
                    tau_outcome_dedup=tau_outcome_dedup,
                    tau_insert=tau_ins,
                    diversity_fraction=div_frac,
                    eviction_weights=config.memory.eviction_weights,
                    max_sources_per_record=config.memory.max_sources_per_record,
                    allow_online_records=False,
                    seed=seed,
                    device=dev,
                )
                acct = populate_store_with_policy(
                    base_model, train_sampler, store, policy=pol, seed=seed, batch_size=config.training.batch_size, device=dev
                )
                ret = _make_retriever(config, store, sim_floor=sim_floor)
                bridge = _build_bridge(config).to(dev)
                model = MemoryAugmentedWorldModel(
                    base_model=base_model, bridge=bridge, retriever=ret,
                    key_grid_size=key_grid_size, value_grid_size=config.memory.value_grid_size,
                    freeze_base_model=True, retrieval_scope="k0_only",
                )
                trainer = M3Trainer(
                    model, optimizer=_build_optimizer(model.online_parameters(), config.training),
                    config=_build_trainer_config(config), device=dev,
                    output_dir=out_root / f"cap_{cap}" / pol / f"seed_{seed}",
                )
                trainer.train(
                    train_sampler, val_sampler, num_steps=config.training.num_steps,
                    batch_size=config.training.batch_size, val_every=config.training.val_every,
                    checkpoint_every=config.training.checkpoint_every, seed=seed,
                    config_dict=config.to_dict(), condition=f"v3_cap_{cap}_{pol}",
                )
                ev = trainer.evaluate(test_sampler, batch_size=config.training.batch_size, eval_seed=seed, mode="normal")
                per_seed[str(seed)] = {"metrics": ev, "accounting": acct}
            losses = [per_seed[str(s)]["metrics"]["val_loss"] for s in eval_seeds]
            sims = [per_seed[str(s)]["metrics"]["val_mean_top1_sim"] for s in eval_seeds]
            cap_out[pol] = {
                "val_loss_mean": float(np.mean(losses)),
                "val_loss_std": float(np.std(losses, ddof=0)),
                "mean_top1_sim": float(np.mean(sims)),
                "per_seed": per_seed,
            }
        results[str(cap)] = cap_out
    (out_root / "surprise_capacity_v3.json").write_text(
        json.dumps(_sanitize_json_obj(results), indent=2, sort_keys=True), encoding="utf-8"
    )
    return results
