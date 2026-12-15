"""Tests for M3 Validation V2 checkpoint provenance, exact resumption, eviction, and statistics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from acwl.contracts.types import ActionSpaceSpec
from acwl.data.storage import EpisodeKey, EpisodeReplayStore
from acwl.memory.episodic import EpisodicMemoryStore
from acwl.memory.retriever import MemoryRetriever
from acwl.models.memory_bridge import MemoryConditionedBridge
from acwl.models.memory_world_model import MemoryAugmentedWorldModel, validate_m2_checkpoint
from acwl.models.world_model import WorldModel
from acwl.training.checkpoint import save_checkpoint
from acwl.training.m3_dataset import M3ReplaySampler
from acwl.training.m3_trainer import M3Trainer, populate_episodic_store
from acwl.training.m3_v2_analysis import compute_paired_statistics, evaluate_per_starting_state


def _frame(v: int) -> np.ndarray:
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[..., 0] = v % 256
    arr[..., 1] = (v * 3 + 7) % 256
    arr[..., 2] = (v * 5 + 11) % 256
    return arr


def _make_replay(tmp_path: Path) -> tuple[EpisodeReplayStore, tuple[EpisodeKey, ...], tuple[EpisodeKey, ...]]:
    store = EpisodeReplayStore(tmp_path / "replay")
    for ep_id in range(6):
        for step in range(4):
            store.add_transition(
                env_id="MiniGrid-DoorKey-5x5-v0",
                run_id="r0",
                episode_id=ep_id,
                step_id=step,
                seed=100 + ep_id,
                obs_rgb=_frame(ep_id * 10 + step),
                next_obs_rgb=_frame(ep_id * 10 + step + 1),
                action_native=(step + ep_id) % 4,
                action_token=(step + ep_id) % 4,
                action_repeat=1,
                reward=0.0,
                terminated=(step == 3),
                truncated=False,
            )
    tr = tuple(("MiniGrid-DoorKey-5x5-v0", "r0", i) for i in range(4))
    te = tuple(("MiniGrid-DoorKey-5x5-v0", "r0", i) for i in range(4, 6))
    return store, tr, te


def test_validate_m2_checkpoint_and_strict_checks(tmp_path: Path) -> None:
    spec = ActionSpaceSpec(space_type="Discrete", n=4, action_names=("a", "b", "c", "d"))
    base = WorldModel.from_action_space_spec(
        spec, channels=(8, 16, 32, 32), latent_dim=32, predictor_hidden_dim=32, action_embed_dim=16
    )
    opt = torch.optim.AdamW(base.online_parameters(), lr=1e-3)
    ckpt_path = tmp_path / "m2_final.pt"
    save_checkpoint(
        ckpt_path,
        world_model=base,
        optimizer=opt,
        step=12,
        config={"latent_dim": 32, "num_actions": 4},
        split_metadata={"env_id": "MiniGrid-DoorKey-5x5-v0"},
        overwrite=True,
    )

    fresh_base = WorldModel.from_action_space_spec(
        spec, channels=(8, 16, 32, 32), latent_dim=32, predictor_hidden_dim=32, action_embed_dim=16
    )
    bridge = MemoryConditionedBridge(latent_dim=32, num_heads=4, num_mem_tokens=4)
    m3 = MemoryAugmentedWorldModel(
        base_model=fresh_base,
        bridge=bridge,
        retriever=None,
        key_grid_size=2,
        value_grid_size=2,
        freeze_base_model=True,
        retrieval_scope="k0_only",
    )
    prov = validate_m2_checkpoint(ckpt_path, m3)
    assert prov["step"] == 12
    assert prov["missing_keys"] == []
    assert prov["unexpected_keys"] == []
    assert prov["all_finite"] is True
    assert prov["exact_param_match"] is True
    assert prov["base_model_frozen"] is True
    assert prov["base_model_eval_mode"] is True


def test_m3_trainer_exact_deterministic_resumption(tmp_path: Path) -> None:
    replay, tr_keys, te_keys = _make_replay(tmp_path)
    sid_map = {k: f"s{k[2]}" if k in tr_keys else "s_test" for k in (*tr_keys, *te_keys)}
    anc_map = {k: 1 for k in (*tr_keys, *te_keys)}

    tr_sampler = M3ReplaySampler(
        replay,
        context_length=2,
        horizon=2,
        split_tag="train",
        episode_keys=tr_keys,
        starting_state_id_by_episode=sid_map,
        anchor_step_by_episode=anc_map,
    )
    te_sampler = M3ReplaySampler(
        replay,
        context_length=2,
        horizon=2,
        split_tag="test",
        episode_keys=te_keys,
        starting_state_id_by_episode=sid_map,
        anchor_step_by_episode=anc_map,
    )

    spec = ActionSpaceSpec(space_type="Discrete", n=4, action_names=("left", "right", "forward", "toggle"))
    torch.manual_seed(7)
    base_init = WorldModel.from_action_space_spec(
        spec, channels=(8, 16, 32, 32), latent_dim=32, predictor_hidden_dim=32, action_embed_dim=16
    )
    base_sd = {k: v.clone() for k, v in base_init.state_dict().items()}
    bridge_init = MemoryConditionedBridge(latent_dim=32, num_heads=4, num_mem_tokens=4)
    bridge_sd = {k: v.clone() for k, v in bridge_init.state_dict().items()}

    def _build_trainer() -> M3Trainer:
        b = WorldModel.from_action_space_spec(
            spec, channels=(8, 16, 32, 32), latent_dim=32, predictor_hidden_dim=32, action_embed_dim=16
        )
        b.load_state_dict(base_sd)
        b.requires_grad_(False)
        b.eval()
        store = EpisodicMemoryStore(capacity=32, latent_dim=32, key_grid_size=2, value_grid_size=2, num_actions=4)
        populate_episodic_store(b, tr_sampler, store, use_surprise=False, batch_size=4)
        ret = MemoryRetriever(store, top_m=2, sim_floor=-1.0)
        br = MemoryConditionedBridge(latent_dim=32, num_heads=4, num_mem_tokens=4)
        br.load_state_dict(bridge_sd)
        m3 = MemoryAugmentedWorldModel(
            base_model=b, bridge=br, retriever=ret, key_grid_size=2, value_grid_size=2, freeze_base_model=True
        )
        opt = torch.optim.AdamW(m3.online_parameters(), lr=1e-3)
        return M3Trainer(m3, optimizer=opt, output_dir=tmp_path / "run")

    # 1) Uninterrupted 6 steps
    t_full = _build_trainer()
    hist_full = t_full.train(tr_sampler, None, num_steps=6, batch_size=2, val_every=0, checkpoint_every=0, seed=42, config_dict={})

    # 2) Interrupted after 3 steps, then resumed for remaining 3 steps
    t_part1 = _build_trainer()
    hist_p1 = t_part1.train(tr_sampler, None, num_steps=3, batch_size=2, val_every=0, checkpoint_every=3, seed=42, config_dict={})
    resume_ckpt = tmp_path / "run/checkpoints/resume_latest.pt"
    assert resume_ckpt.exists()

    t_part2 = _build_trainer()
    hist_p2 = t_part2.train(tr_sampler, None, num_steps=6, batch_size=2, val_every=0, checkpoint_every=0, seed=42, config_dict={}, resume_from=resume_ckpt)

    assert len(hist_p1) == 3 and len(hist_p2) == 3
    assert math.isclose(hist_full[-1]["loss"], hist_p2[-1]["loss"], rel_tol=1e-6, abs_tol=1e-6)
    for (n1, p1), (n2, p2) in zip(
        t_full.world_model.bridge.state_dict().items(),
        t_part2.world_model.bridge.state_dict().items(),
    ):
        assert n1 == n2 and torch.allclose(p1, p2, atol=1e-6, rtol=1e-6)

    # Also verify per-starting-state evaluation & paired statistics
    per_state_a = evaluate_per_starting_state(
        t_full.world_model,
        te_sampler,
        action_names=spec.action_names,
        starting_state_id_by_episode=te_sampler.starting_state_id_by_episode,
        anchor_step_by_episode=te_sampler.anchor_step_by_episode,
    )
    assert set(per_state_a.keys()) == {"s_test"}
    stats = compute_paired_statistics(
        {
            "episodic_surprise_prioritized": {"s0": {"loss": 0.1}, "s1": {"loss": 0.2}},
            "zeroed_memory_bridge": {"s0": {"loss": 0.3}, "s1": {"loss": 0.5}},
        }
    )
    assert stats["surprise_minus_zeroed"]["n_states"] == 2.0
    assert stats["surprise_minus_zeroed"]["mean_diff"] == pytest.approx(-0.25)


def test_store_eviction_and_duplicate_counters() -> None:
    store = EpisodicMemoryStore(capacity=2, latent_dim=4, key_grid_size=2, value_grid_size=2, num_actions=4, diversity_fraction=0.0)
    d = torch.zeros((4, 4), dtype=torch.float32)
    for i in range(3):
        k = torch.zeros((16,), dtype=torch.float32)
        k[i] = 1.0
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", i),
            step_id=0,
            starting_state_id=None,
            obs_frame_id=f"f{i}",
            next_obs_frame_id=f"fn{i}",
            state_key=k,
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=d,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=float(i + 1),
            salience=0.1,
            encoder_step=0,
            force_insert=(i == 2),
        )
    assert store.eviction_count == 1
    with pytest.raises(ValueError, match="already exists"):
        k2 = torch.zeros((16,), dtype=torch.float32)
        k2[2] = 1.0
        store.add(
            env_id="E",
            split_tag="train",
            episode_key=("E", "r0", 2),
            step_id=0,
            starting_state_id=None,
            obs_frame_id="f2",
            next_obs_frame_id="fn2",
            state_key=k2,
            action_token=0,
            action_repeat=1,
            outcome_delta_compact=d,
            reward=0.0,
            terminated=False,
            truncated=False,
            pred_error=0.1,
            surprise=1.0,
            salience=0.1,
            encoder_step=0,
        )
    assert store.duplicate_rejected_count == 1
