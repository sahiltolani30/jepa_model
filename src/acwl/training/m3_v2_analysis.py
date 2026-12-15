"""M3 Validation V2: per-starting-state evaluation, paired statistics, and capacity experiment."""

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
from acwl.data.storage import EpisodeKey, EpisodeReplayStore
from acwl.memory.episodic import EpisodicMemoryStore
from acwl.memory.ops import canonical_device
from acwl.memory.retriever import MemoryRetriever
from acwl.memory.surprise import SurpriseScorer
from acwl.models.memory_world_model import MemoryAugmentedWorldModel, validate_m2_checkpoint
from acwl.models.world_model import WorldModel
from acwl.seeding import seed_everything
from acwl.training.dataset import ReplaySequenceSampler
from acwl.training.losses import compute_horizon_weights, compute_world_model_loss
from acwl.training.m3_dataset import M3ReplaySampler
from acwl.training.m3_experiment import (
    _build_base_world_model,
    _build_bridge,
    _build_optimizer,
    _build_trainer_config,
    _make_retriever,
    _obtain_frozen_base_model,
    _prepare_replay_and_splits,
    _sanitize_json_obj,
)
from acwl.training.m3_trainer import (
    M3Trainer,
    _pairwise_latent_huber,
    calibrate_memory_on_val,
    evaluate_counterfactual_ranking,
    evaluate_static_toggle_h1,
    populate_episodic_store,
)
from acwl.training.trainer import M2Trainer


def _t_cdf_approx(t_stat: float, df: int) -> float:
    """Two-sided p-value approximation via exact Student-t / normal fallback."""
    try:
        from scipy import stats  # type: ignore[import-untyped]

        return float(2.0 * stats.t.sf(abs(t_stat), df=df))
    except Exception:
        # Cornish-Fisher / normal approximation when scipy is absent
        z = abs(t_stat)
        if df > 0:
            z = z * (1.0 - 1.0 / (4.0 * float(df)))
        return float(math.erfc(z / math.sqrt(2.0)))


def _t_crit_95(df: int) -> float:
    """97.5th percentile of Student-t with ``df`` degrees of freedom."""
    try:
        from scipy import stats  # type: ignore[import-untyped]

        return float(stats.t.ppf(0.975, df=df))
    except Exception:
        # Exact small-df table + asymptotic expansion
        table = {
            1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
            6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
            15: 2.131, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042,
        }
        if df in table:
            return table[df]
        if df <= 0:
            return 1.96
        return 1.96 + 2.372 / float(df) + 2.822 / float(df * df)


@torch.no_grad()
def evaluate_per_starting_state(
    model: WorldModel | MemoryAugmentedWorldModel,
    eval_sampler: Any,
    *,
    action_names: Sequence[str],
    starting_state_id_by_episode: Mapping[EpisodeKey, str],
    anchor_step_by_episode: Mapping[EpisodeKey, int],
    horizon_weights: Sequence[float] | None = None,
    huber_delta: float = 1.0,
    normalize_features: bool = True,
    one_step_weight: float = 0.5,
    mode: str = "normal",
    eval_seed: int = 0,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> dict[str, dict[str, float]]:
    """Compute test metrics grouped independently by ``starting_state_id``."""
    dev = canonical_device(device)
    was_training = model.training
    model.eval()

    toggle_idx: int | None = None
    for idx, name in enumerate(action_names):
        if isinstance(name, str) and name.strip().lower() == "toggle":
            toggle_idx = idx
            break

    acc: dict[str, dict[str, Any]] = {}
    anchor_groups: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    try:
        for batch in eval_sampler.iter_batches(batch_size, shuffle=False):
            batch_dev = batch.to(dev)
            ctx_actions = (
                batch_dev.context_actions
                if batch_dev.context_actions.shape[1] > 0
                else None
            )
            if isinstance(model, MemoryAugmentedWorldModel):
                query_meta = batch_dev.to_query_metadata(for_training=False)
                out = model(
                    context_obs_hwc=batch_dev.context_obs,
                    rollout_actions=batch_dev.rollout_actions,
                    target_obs_hwc=batch_dev.target_obs,
                    context_actions=ctx_actions,
                    context_mask=batch_dev.context_mask,
                    action_mask=batch_dev.valid_mask,
                    action_repeats=batch_dev.action_repeats,
                    query_meta=query_meta,
                    eval_mode=mode,  # type: ignore[arg-type]
                    eval_seed=eval_seed,
                )
                hit_0 = out.retrieval_hit_mask[:, 0].detach().cpu()
                gate_0 = out.gate_values[:, 0].abs().detach().cpu()
                corr_0 = (
                    (out.pred_latents[:, 0] - out.pred_latents_base[:, 0])
                    .norm(p=2, dim=-1)
                    .mean(dim=-1)
                    .detach()
                    .cpu()
                )
                sim_0 = out.max_similarity[:, 0].detach().cpu()
                alpha_val = float(model.bridge.alpha_mem.detach().item())
            else:
                out = model(
                    context_obs_hwc=batch_dev.context_obs,
                    rollout_actions=batch_dev.rollout_actions,
                    target_obs_hwc=batch_dev.target_obs,
                    context_actions=ctx_actions,
                    context_mask=batch_dev.context_mask,
                    action_mask=batch_dev.valid_mask,
                )
                bsz_cur = int(batch_dev.context_obs.shape[0])
                hit_0 = torch.zeros((bsz_cur,), dtype=torch.bool)
                gate_0 = torch.zeros((bsz_cur,), dtype=torch.float32)
                corr_0 = torch.zeros((bsz_cur,), dtype=torch.float32)
                sim_0 = torch.zeros((bsz_cur,), dtype=torch.float32)
                alpha_val = 0.0

            assert out.target_latents is not None
            horizon = int(batch_dev.target_obs.shape[1])
            w_h = compute_horizon_weights(horizon, horizon_weights).to(dev)
            pred = out.pred_latents
            tgt = out.target_latents
            if normalize_features:
                pred = F.normalize(pred, p=2, dim=-1, eps=1e-8)
                tgt = F.normalize(tgt, p=2, dim=-1, eps=1e-8)
            per_step_huber = F.huber_loss(
                pred, tgt, reduction="none", delta=huber_delta
            ).mean(dim=(-2, -1))
            valid_f = batch_dev.valid_mask.to(dtype=torch.float32)
            row_w_sum = (valid_f * w_h.unsqueeze(0)).sum(dim=-1).clamp_min(1e-8)
            row_pred_loss = (per_step_huber * valid_f * w_h.unsqueeze(0)).sum(dim=-1) / row_w_sum
            row_h1_loss = per_step_huber[:, 0]
            row_total_loss = row_pred_loss + one_step_weight * row_h1_loss

            frame_diff = (
                (batch_dev.context_obs[:, -1] - batch_dev.target_obs[:, 0])
                .abs()
                .amax(dim=(1, 2, 3))
            )
            step0_cpu = batch_dev.step_ids[:, 0].detach().cpu().tolist()
            act0_cpu = batch_dev.rollout_actions[:, 0].detach().cpu().tolist()
            valid0_cpu = batch_dev.valid_mask[:, 0].detach().cpu().tolist()

            for i, ep_key in enumerate(batch_dev.episode_keys):
                if not valid0_cpu[i]:
                    continue
                s_id = starting_state_id_by_episode.get(ep_key)
                if s_id is None:
                    continue
                st = acc.setdefault(
                    s_id,
                    {
                        "loss_sum": 0.0,
                        "h1_sum": 0.0,
                        "count": 0,
                        "hit_sum": 0.0,
                        "gate_sum": 0.0,
                        "corr_sum": 0.0,
                        "sim_sum": 0.0,
                        "sim_cnt": 0,
                        "toggle_sum": 0.0,
                        "toggle_cnt": 0,
                        "alpha_mem": alpha_val,
                    },
                )
                st["loss_sum"] += float(row_total_loss[i].item())
                st["h1_sum"] += float(row_h1_loss[i].item())
                st["count"] += 1
                st["hit_sum"] += float(bool(hit_0[i].item()))
                st["gate_sum"] += float(gate_0[i].item())
                st["corr_sum"] += float(corr_0[i].item())
                if bool(hit_0[i].item()):
                    st["sim_sum"] += float(sim_0[i].item())
                    st["sim_cnt"] += 1
                if (
                    toggle_idx is not None
                    and int(act0_cpu[i]) == toggle_idx
                    and float(frame_diff[i].item()) <= 1e-6
                ):
                    st["toggle_sum"] += float(row_h1_loss[i].item())
                    st["toggle_cnt"] += 1

                anc = anchor_step_by_episode.get(ep_key)
                if anc is not None and int(step0_cpu[i]) == int(anc):
                    anchor_groups.setdefault(s_id, {})[int(act0_cpu[i])] = (
                        out.pred_latents[i, 0].detach().cpu(),
                        out.target_latents[i, 0].detach().cpu(),
                        batch_dev.target_obs[i, 0].detach().cpu(),
                    )
    finally:
        model.train(was_training)

    per_state: dict[str, dict[str, float]] = {}
    for s_id in sorted(acc.keys()):
        st = acc[s_id]
        n = max(1, int(st["count"]))
        cf_top1 = float("nan")
        cf_probes = 0.0
        cf_chance = float("nan")
        acts_map = anchor_groups.get(s_id, {})
        if len(acts_map) >= 2:
            act_keys = sorted(acts_map.keys())
            obs_stack = torch.stack([acts_map[a][2] for a in act_keys], dim=0)
            max_diff = max(
                float((obs_stack[i] - obs_stack[j]).abs().max().item())
                for i in range(len(act_keys))
                for j in range(i + 1, len(act_keys))
            )
            if max_diff > 1e-6:
                tgt_stack = torch.stack([acts_map[a][1] for a in act_keys], dim=0)
                corr_cnt = 0
                for idx_a, a in enumerate(act_keys):
                    pred_a = acts_map[a][0].unsqueeze(0).expand_as(tgt_stack)
                    dists = _pairwise_latent_huber(
                        pred_a,
                        tgt_stack,
                        normalize_features=normalize_features,
                        huber_delta=huber_delta,
                    )
                    if int(torch.argmin(dists).item()) == idx_a:
                        corr_cnt += 1
                cf_probes = float(len(act_keys))
                cf_top1 = float(corr_cnt) / cf_probes
                cf_chance = 1.0 / cf_probes

        per_state[s_id] = {
            "loss": st["loss_sum"] / float(n),
            "h1_loss": st["h1_sum"] / float(n),
            "num_windows": float(st["count"]),
            "retrieval_hit_rate": st["hit_sum"] / float(n),
            "gate_activation_mean": st["gate_sum"] / float(n),
            "correction_magnitude": st["corr_sum"] / float(n),
            "mean_top1_sim": (
                st["sim_sum"] / float(st["sim_cnt"]) if st["sim_cnt"] > 0 else 0.0
            ),
            "alpha_mem": float(st["alpha_mem"]),
            "static_toggle_h1": (
                st["toggle_sum"] / float(st["toggle_cnt"])
                if st["toggle_cnt"] > 0
                else float("nan")
            ),
            "static_toggle_count": float(st["toggle_cnt"]),
            "cf_top1": cf_top1,
            "cf_probes": cf_probes,
            "cf_chance": cf_chance,
        }
    return per_state


def compute_paired_statistics(
    per_state_by_cond: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    metric: str = "loss",
) -> dict[str, dict[str, float]]:
    """Compute paired differences, 95% CIs, Cohen's d_z, and p-values across starting states."""
    pairs = (
        ("episodic_surprise_prioritized", "zeroed_memory_bridge", "surprise_minus_zeroed"),
        ("episodic_surprise_prioritized", "retrieval_shuffled_control", "surprise_minus_shuffled"),
        ("episodic_surprise_prioritized", "action_mismatch_retrieval", "surprise_minus_mismatch"),
        ("episodic_uniform_no_surprise", "zeroed_memory_bridge", "uniform_minus_zeroed"),
        ("episodic_uniform_no_surprise", "retrieval_shuffled_control", "uniform_minus_shuffled"),
        ("episodic_uniform_no_surprise", "action_mismatch_retrieval", "uniform_minus_mismatch"),
        ("episodic_surprise_prioritized", "episodic_uniform_no_surprise", "surprise_minus_uniform"),
    )
    results: dict[str, dict[str, float]] = {}
    for cond_a, cond_b, label in pairs:
        map_a = per_state_by_cond.get(cond_a, {})
        map_b = per_state_by_cond.get(cond_b, {})
        common_states = sorted(set(map_a.keys()) & set(map_b.keys()))
        diffs = np.asarray(
            [float(map_a[s][metric]) - float(map_b[s][metric]) for s in common_states],
            dtype=np.float64,
        )
        diffs = diffs[np.isfinite(diffs)]
        n = int(diffs.size)
        if n < 2:
            results[label] = {
                "n_states": float(n),
                "mean_diff": float(np.mean(diffs)) if n == 1 else float("nan"),
                "std_diff": float("nan"),
                "ci95_low": float("nan"),
                "ci95_high": float("nan"),
                "cohens_dz": float("nan"),
                "p_value": float("nan"),
            }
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
            t_stat = 0.0
            p_val = 1.0 if mean_d == 0.0 else 0.0
            dz = 0.0
        results[label] = {
            "n_states": float(n),
            "mean_diff": mean_d,
            "std_diff": std_d,
            "ci95_low": mean_d - t_crit * se,
            "ci95_high": mean_d + t_crit * se,
            "cohens_dz": dz,
            "p_value": p_val,
        }
    return results


def _summarize_store_distribution(store: EpisodicMemoryStore, pop_stats: dict[str, int]) -> dict[str, Any]:
    n = len(store)
    surp = store._surprise_cpu[:n].numpy() if n > 0 else np.asarray([], dtype=np.float32)
    age = (
        (store.logical_clock - store._last_used_step_cpu[:n]).clamp_min(0).numpy()
        if n > 0
        else np.asarray([], dtype=np.int64)
    )
    hits = store.hit_count.numpy() if n > 0 else np.asarray([], dtype=np.int64)
    unique_states = sorted({s for s in store._starting_state_ids if s is not None})
    return {
        "capacity": int(store.capacity),
        "store_size": int(n),
        "occupancy_ratio": float(n) / float(store.capacity),
        "inserted": int(pop_stats.get("inserted", 0)),
        "merged": int(pop_stats.get("merged", 0)),
        "skipped_low_priority": int(pop_stats.get("skipped_low_priority", 0)),
        "evictions": int(store.eviction_count),
        "duplicate_rejected": int(store.duplicate_rejected_count),
        "eviction_pressure_active": bool(store.eviction_count > 0 or pop_stats.get("skipped_low_priority", 0) > 0),
        "unique_starting_states_retained": len(unique_states),
        "surprise_mean": float(np.mean(surp)) if n > 0 else 0.0,
        "surprise_std": float(np.std(surp)) if n > 0 else 0.0,
        "surprise_min": float(np.min(surp)) if n > 0 else 0.0,
        "surprise_max": float(np.max(surp)) if n > 0 else 0.0,
        "record_age_mean": float(np.mean(age)) if n > 0 else 0.0,
        "record_age_max": float(np.max(age)) if n > 0 else 0.0,
        "hit_count_total": int(np.sum(hits)) if n > 0 else 0,
    }


def run_capacity_experiment(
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
    capacities: Sequence[int] = (64, 128, 256),
    eval_seeds: Sequence[int] | None = None,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Compare uniform vs surprise-prioritized memory under real eviction pressure."""
    dev = canonical_device(config.training.device)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = tuple(eval_seeds) if eval_seeds is not None else config.eval_seeds
    cap_results: dict[str, Any] = {}

    for cap in capacities:
        cap_dir = out_root / f"capacity_{cap}"
        cap_dir.mkdir(parents=True, exist_ok=True)
        cond_out: dict[str, Any] = {}
        for use_surprise, cond_name in (
            (False, "episodic_uniform_no_surprise"),
            (True, "episodic_surprise_prioritized"),
        ):
            per_seed: dict[str, Any] = {}
            for seed in seeds:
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
                    tau_insert=config.memory.tau_insert,
                    diversity_fraction=config.memory.diversity_fraction,
                    eviction_weights=config.memory.eviction_weights,
                    max_sources_per_record=config.memory.max_sources_per_record,
                    allow_online_records=False,
                    seed=seed,
                    device=dev,
                )
                scorer = (
                    SurpriseScorer(
                        huber_delta=config.memory.surprise_huber_delta,
                        ema_decay=config.memory.surprise_ema_decay,
                        clip_z=config.memory.surprise_clip_z,
                        eps=config.memory.surprise_eps,
                    )
                    if use_surprise
                    else None
                )
                pop_stats = populate_episodic_store(
                    base_model,
                    train_sampler,
                    store,
                    use_surprise=use_surprise,
                    surprise_scorer=scorer,
                    batch_size=config.training.batch_size,
                    device=dev,
                )
                ret = _make_retriever(config, store, sim_floor=sim_floor)
                bridge = _build_bridge(config).to(dev)
                model = MemoryAugmentedWorldModel(
                    base_model=base_model,
                    bridge=bridge,
                    retriever=ret,
                    key_grid_size=key_grid_size,
                    value_grid_size=config.memory.value_grid_size,
                    freeze_base_model=True,
                    retrieval_scope="k0_only",
                )
                trainer = M3Trainer(
                    model,
                    optimizer=_build_optimizer(model.online_parameters(), config.training),
                    config=_build_trainer_config(config),
                    device=dev,
                    output_dir=cap_dir / f"seed_{seed}" / cond_name,
                )
                trainer.train(
                    train_sampler,
                    val_sampler,
                    num_steps=config.training.num_steps,
                    batch_size=config.training.batch_size,
                    val_every=config.training.val_every,
                    checkpoint_every=config.training.checkpoint_every,
                    seed=seed,
                    config_dict=config.to_dict(),
                    condition=f"cap_{cap}_{cond_name}",
                )
                ev = trainer.evaluate(
                    test_sampler,
                    batch_size=config.training.batch_size,
                    eval_seed=seed,
                    mode="normal",
                )
                cf_res = evaluate_counterfactual_ranking(
                    model,
                    test_sampler,
                    anchor_step_by_episode=test_sampler.anchor_step_by_episode,
                    starting_state_id_by_episode=test_sampler.starting_state_id_by_episode,
                    batch_size=config.training.batch_size,
                    eval_seed=seed,
                    normalize_features=config.model.normalize_features,
                    huber_delta=config.loss.huber_delta,
                    mode="normal",
                    device=dev,
                )
                tog_res = evaluate_static_toggle_h1(
                    model,
                    test_sampler,
                    action_names=action_spec.action_names,
                    batch_size=config.training.batch_size,
                    eval_seed=seed,
                    normalize_features=config.model.normalize_features,
                    huber_delta=config.loss.huber_delta,
                    mode="normal",
                    device=dev,
                )
                ev_full = {**ev, **cf_res, **tog_res}
                per_seed[str(seed)] = {
                    "metrics": {k: float(v) for k, v in ev_full.items()},
                    "store_distribution": _summarize_store_distribution(store, pop_stats),
                }
            losses = [per_seed[str(s)]["metrics"]["val_loss"] for s in seeds]
            cond_out[cond_name] = {
                "val_loss_mean": float(np.mean(losses)),
                "val_loss_std": float(np.std(losses, ddof=0)),
                "per_seed": per_seed,
            }
        cap_summary = {
            "capacity": int(cap),
            "conditions": cond_out,
            "surprise_minus_uniform_loss": (
                cond_out["episodic_surprise_prioritized"]["val_loss_mean"]
                - cond_out["episodic_uniform_no_surprise"]["val_loss_mean"]
            ),
        }
        (cap_dir / "capacity_results.json").write_text(
            json.dumps(_sanitize_json_obj(cap_summary), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        cap_results[str(cap)] = cap_summary
    return cap_results
