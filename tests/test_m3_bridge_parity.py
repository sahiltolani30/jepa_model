"""Spec-driven M3.2 tests for exact M2 parity, checkpoints, eval controls, and gradients."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from acwl.memory.episodic import EpisodicMemoryStore
from acwl.memory.keys import compute_outcome_delta, project_spatial_key
from acwl.memory.retriever import MemoryQueryMetadata, MemoryRetriever, RetrievedMemoryBatch
from acwl.models.memory_bridge import MemoryConditionedBridge
from acwl.models.memory_world_model import MemoryAugmentedWorldModel, load_m2_backbone
from acwl.models.world_model import WorldModel
from acwl.training.checkpoint import load_checkpoint, save_checkpoint


def _devices() -> list[str]:
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs


def _build_small_world_model(*, num_actions: int = 4, latent_dim: int = 32) -> WorldModel:
    return WorldModel(
        num_actions=num_actions,
        channels=(8, 16, 32, 32),
        latent_dim=latent_dim,
        predictor_hidden_dim=32,
        action_embed_dim=16,
        max_context_length=8,
        target_grid_size=4,
        num_heads=4,
    )


def _add_train_record(
    store: EpisodicMemoryStore,
    base_model: WorldModel,
    obs_cur: torch.Tensor,
    obs_next: torch.Tensor,
    action: int = 1,
) -> None:
    grid_shape = base_model.online_encoder.grid_shape(obs_cur.shape[1], obs_cur.shape[2])
    with torch.no_grad():
        z_cur = base_model.encode_target(obs_cur)
        z_next = base_model.encode_target(obs_next)
        state_key = project_spatial_key(z_cur, grid_shape, store.key_grid_size)[0]
        outcome_delta = compute_outcome_delta(
            z_next, z_cur, grid_shape, store.value_grid_size
        )[0][0]
    store.add(
        env_id="MiniGrid-DoorKey-5x5-v0",
        split_tag="train",
        episode_key=("MiniGrid-DoorKey-5x5-v0", "run_train", 0),
        step_id=0,
        starting_state_id="start_0",
        obs_frame_id="ep_train_0:0",
        next_obs_frame_id="ep_train_0:1",
        state_key=state_key,
        action_token=action,
        action_repeat=1,
        outcome_delta_compact=outcome_delta,
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=1.0,
        surprise=1.0,
        salience=1.0,
        encoder_step=0,
    )


def _make_query_meta(
    *,
    batch_size: int,
    split_tag: str,
    prefix: str,
    anchor_step: int = 1,
) -> MemoryQueryMetadata:
    return MemoryQueryMetadata(
        env_ids=tuple("MiniGrid-DoorKey-5x5-v0" for _ in range(batch_size)),
        split_tag=split_tag,  # type: ignore[arg-type]
        episode_keys=tuple(
            ("MiniGrid-DoorKey-5x5-v0", f"run_{split_tag}", i + 10)
            for i in range(batch_size)
        ),
        anchor_steps=torch.full((batch_size,), anchor_step, dtype=torch.long),
        starting_state_ids=tuple(f"start_{prefix}_{i}" for i in range(batch_size)),
        query_frame_ids=tuple(f"{prefix}_{i}:{anchor_step}" for i in range(batch_size)),
        target_frame_ids=(
            tuple(f"{prefix}_{i}:{anchor_step + 1}" for i in range(batch_size))
            if split_tag == "train"
            else None
        ),
        exclude_exact_clones=(split_tag == "train"),
    )


@pytest.mark.parametrize("device_str", _devices())
def test_m2_parity_empty_alpha_zero_mixed_invalid_and_zeroed_bridge(
    device_str: str,
) -> None:
    """Exact 0.0 max_abs_diff vs M2 WorldModel on CPU and MPS across all parity regimes."""
    torch.manual_seed(21)
    device = torch.device(device_str)
    base_model = _build_small_world_model(num_actions=4, latent_dim=32).to(device)
    base_model.eval()

    obs = torch.randint(0, 256, (3, 2, 32, 32, 3), dtype=torch.uint8, device=device)
    actions = torch.tensor([[1, 2], [0, 3], [1, 1]], dtype=torch.long, device=device)
    with torch.no_grad():
        m2_out = base_model(obs, actions)

    # (a) Empty store
    empty_store = EpisodicMemoryStore(
        capacity=16,
        key_grid_size=2,
        value_grid_size=2,
        latent_dim=32,
        num_actions=4,
        device=device,
    )
    empty_retriever = MemoryRetriever(empty_store, top_m=2, sim_floor=-1.0)
    bridge_zero = MemoryConditionedBridge(
        latent_dim=32, num_heads=4, num_mem_tokens=4, init_alpha_mem=0.0
    ).to(device)
    m3_empty = MemoryAugmentedWorldModel(
        base_model, bridge_zero, empty_retriever, key_grid_size=2, value_grid_size=2
    ).to(device)
    m3_empty.eval()

    q_meta = _make_query_meta(batch_size=3, split_tag="val", prefix="val_p", anchor_step=1)
    with torch.no_grad():
        out_a = m3_empty(obs, actions, query_meta=q_meta)
    assert float((out_a.pred_latents - m2_out.pred_latents).abs().max().item()) == 0.0
    assert torch.equal(out_a.z_context, m2_out.z_context)

    # (b) Active hits with alpha_mem == 0.0
    pop_store = EpisodicMemoryStore(
        capacity=16,
        key_grid_size=2,
        value_grid_size=2,
        latent_dim=32,
        num_actions=4,
        device=device,
    )
    _add_train_record(pop_store, base_model, obs[:1, -1], obs[1:2, -1], action=1)
    pop_retriever = MemoryRetriever(pop_store, top_m=2, sim_floor=-1.0)
    m3_alpha0 = MemoryAugmentedWorldModel(
        base_model, bridge_zero, pop_retriever, key_grid_size=2, value_grid_size=2
    ).to(device)
    m3_alpha0.eval()
    with torch.no_grad():
        out_b = m3_alpha0(obs, actions, query_meta=q_meta)
    assert bool(out_b.retrieval_hit_mask[:, 0].any().item()) is True
    assert float((out_b.pred_latents - m2_out.pred_latents).abs().max().item()) == 0.0

    # (c) Direct bridge test with all-invalid rows inside a mixed batch (non-zero alpha_mem)
    bridge_active = MemoryConditionedBridge(
        latent_dim=32, num_heads=4, num_mem_tokens=4, init_alpha_mem=0.75
    ).to(device)
    z_hat = torch.randn(2, 16, 32, dtype=torch.float32, device=device)
    mixed_batch = RetrievedMemoryBatch(
        outcome_deltas=torch.randn(2, 2, 4, 32, dtype=torch.float32, device=device),
        weights=torch.tensor([[0.6, 0.4], [0.0, 0.0]], dtype=torch.float32, device=device),
        valid_mask=torch.tensor([[True, True], [False, False]], dtype=torch.bool, device=device),
        max_similarity=torch.tensor([0.9, 0.0], dtype=torch.float32, device=device),
        mean_surprise=torch.tensor([1.0, 0.0], dtype=torch.float32, device=device),
        retrieved_indices=torch.tensor([[0, 1], [-1, -1]], dtype=torch.long, device=device),
    )
    bridge_out = bridge_active(z_hat, mixed_batch)
    assert float((bridge_out.z_hat_mem[1] - z_hat[1]).abs().max().item()) == 0.0
    assert float(bridge_out.gate_values[1].item()) == 0.0

    # (d) eval_mode="zeroed_bridge" with non-zero alpha_mem
    m3_active = MemoryAugmentedWorldModel(
        base_model, bridge_active, pop_retriever, key_grid_size=2, value_grid_size=2
    ).to(device)
    m3_active.eval()
    with torch.no_grad():
        out_d = m3_active(obs, actions, query_meta=q_meta, eval_mode="zeroed_bridge")
    assert float((out_d.pred_latents - m2_out.pred_latents).abs().max().item()) == 0.0


def test_checkpoint_round_trip_and_load_m2_backbone_parity(tmp_path: Path) -> None:
    """load_m2_backbone and full M3 checkpoint save/load preserve exact 0.0 max_abs_diff."""
    torch.manual_seed(31)
    m2_src = _build_small_world_model(num_actions=4, latent_dim=32)
    m2_opt = torch.optim.AdamW(m2_src.online_parameters(), lr=1e-3)
    m2_ckpt = tmp_path / "m2_backbone.pt"
    save_checkpoint(
        m2_ckpt,
        world_model=m2_src,
        optimizer=m2_opt,
        step=5,
        config={"milestone": "M2"},
        split_metadata={"train": 10},
    )

    m2_fresh = _build_small_world_model(num_actions=4, latent_dim=32)
    bridge = MemoryConditionedBridge(
        latent_dim=32, num_heads=4, num_mem_tokens=4, init_alpha_mem=0.5
    )
    m3_model = MemoryAugmentedWorldModel(m2_fresh, bridge, retriever=None)
    load_m2_backbone(m2_ckpt, m3_model)

    for p_src, p_loaded in zip(
        m2_src.parameters(), m3_model.base_model.parameters(), strict=True
    ):
        assert torch.equal(p_src, p_loaded)
        assert p_loaded.requires_grad is False
    assert m3_model.base_model.training is False

    # Full M3 checkpoint round-trip
    m3_opt = torch.optim.AdamW(m3_model.online_parameters(), lr=1e-3)
    m3_ckpt = tmp_path / "m3_model.pt"
    save_checkpoint(
        m3_ckpt,
        world_model=m3_model,
        optimizer=m3_opt,
        step=10,
        config={"milestone": "M3"},
        split_metadata={"train": 10},
    )

    m3_reloaded = MemoryAugmentedWorldModel(
        _build_small_world_model(num_actions=4, latent_dim=32),
        MemoryConditionedBridge(latent_dim=32, num_heads=4, num_mem_tokens=4),
        retriever=None,
    )
    load_checkpoint(m3_ckpt, world_model=m3_reloaded, restore_rng=False)
    m3_model.eval()
    m3_reloaded.eval()

    obs = torch.randint(0, 256, (2, 1, 32, 32, 3), dtype=torch.uint8)
    actions = torch.tensor([[1, 2], [3, 0]], dtype=torch.long)
    with torch.no_grad():
        out_1 = m3_model(obs, actions)
        out_2 = m3_reloaded(obs, actions)
    assert float((out_1.pred_latents - out_2.pred_latents).abs().max().item()) == 0.0


def test_eval_mode_guards_and_constructor_locks() -> None:
    """Mode-1, k0_only, train-mode eval_mode guard, and action_mismatch num_actions >= 2."""
    base_model = _build_small_world_model(num_actions=4, latent_dim=32)
    bridge = MemoryConditionedBridge(latent_dim=32, num_heads=4, num_mem_tokens=4)

    with pytest.raises(NotImplementedError):
        MemoryAugmentedWorldModel(base_model, bridge, freeze_base_model=False)

    with pytest.raises(ValueError):
        MemoryAugmentedWorldModel(base_model, bridge, retrieval_scope="all")  # type: ignore[arg-type]

    m3_model = MemoryAugmentedWorldModel(base_model, bridge, retriever=None)
    m3_model.train(True)
    obs = torch.randint(0, 256, (2, 1, 32, 32, 3), dtype=torch.uint8)
    actions = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    for bad_mode in ("zeroed_bridge", "retrieval_shuffled", "action_mismatch"):
        with pytest.raises(RuntimeError):
            m3_model(obs, actions, eval_mode=bad_mode)  # type: ignore[arg-type]

    # num_actions < 2 cannot run action_mismatch
    base_1act = _build_small_world_model(num_actions=1, latent_dim=32)
    store_1act = EpisodicMemoryStore(
        capacity=8, key_grid_size=2, value_grid_size=2, latent_dim=32, num_actions=1
    )
    _add_train_record(store_1act, base_1act, obs[:1, 0], obs[1:2, 0], action=0)
    ret_1act = MemoryRetriever(store_1act, top_m=2, sim_floor=-1.0)
    m3_1act = MemoryAugmentedWorldModel(
        base_1act,
        MemoryConditionedBridge(latent_dim=32, num_heads=4, num_mem_tokens=4),
        ret_1act,
    )
    m3_1act.eval()
    q_meta = _make_query_meta(batch_size=2, split_tag="val", prefix="val_1act", anchor_step=1)
    with pytest.raises(ValueError):
        m3_1act(obs, torch.zeros(2, 2, dtype=torch.long), query_meta=q_meta, eval_mode="action_mismatch")


def test_context_obs_4d_5d_and_context_mask_last_step_validation() -> None:
    """Both 4D and 5D context_obs_hwc work; context_mask[:, -1] False raises ValueError."""
    base_model = _build_small_world_model(num_actions=4, latent_dim=32)
    bridge = MemoryConditionedBridge(latent_dim=32, num_heads=4, num_mem_tokens=4)
    m3_model = MemoryAugmentedWorldModel(base_model, bridge, retriever=None)
    m3_model.eval()

    obs_4d = torch.randint(0, 256, (2, 32, 32, 3), dtype=torch.uint8)
    obs_5d = obs_4d.unsqueeze(1)
    actions = torch.tensor([[1, 2], [0, 3]], dtype=torch.long)

    with torch.no_grad():
        out_4d = m3_model(obs_4d, actions)
        out_5d = m3_model(obs_5d, actions)
    assert torch.equal(out_4d.pred_latents, out_5d.pred_latents)

    bad_mask = torch.tensor([[True, False], [True, True]], dtype=torch.bool)
    obs_k2 = torch.randint(0, 256, (2, 2, 32, 32, 3), dtype=torch.uint8)
    with pytest.raises(ValueError):
        m3_model(obs_k2, actions, context_mask=bad_mask)


def test_alpha_mem_zero_step1_vs_step2_gradients() -> None:
    """At alpha_mem=0, step 1 updates alpha_mem.grad (!=0) while MLP/Attn grads appear on step 2."""
    torch.manual_seed(41)
    base_model = _build_small_world_model(num_actions=4, latent_dim=32)
    store = EpisodicMemoryStore(
        capacity=16, key_grid_size=2, value_grid_size=2, latent_dim=32, num_actions=4
    )
    obs = torch.randint(0, 256, (2, 1, 32, 32, 3), dtype=torch.uint8)
    _add_train_record(store, base_model, obs[:1, 0], obs[1:2, 0], action=1)
    retriever = MemoryRetriever(store, top_m=2, sim_floor=-1.0)
    bridge = MemoryConditionedBridge(
        latent_dim=32, num_heads=4, num_mem_tokens=4, init_alpha_mem=0.0
    )
    m3_model = MemoryAugmentedWorldModel(base_model, bridge, retriever)
    m3_model.train(True)

    opt = torch.optim.AdamW(m3_model.online_parameters(), lr=0.1)
    q_meta = _make_query_meta(batch_size=2, split_tag="train", prefix="tr_g", anchor_step=2)
    actions = torch.tensor([[1, 2], [1, 3]], dtype=torch.long)

    # Step 1: alpha_mem == 0.0 -> alpha_mem gets non-zero grad; MLP/Attn get zero grad
    opt.zero_grad()
    out1 = m3_model(obs, actions, query_meta=q_meta)
    out1.pred_latents.pow(2).mean().backward()
    assert bridge.alpha_mem.grad is not None
    assert float(bridge.alpha_mem.grad.abs().item()) > 0.0
    opt.step()

    # Step 2: alpha_mem != 0.0 -> non-alpha_mem bridge params now receive non-zero gradients
    opt.zero_grad()
    out2 = m3_model(obs, actions, query_meta=q_meta)
    out2.pred_latents.pow(2).mean().backward()
    other_nonzero = any(
        p.grad is not None and float(p.grad.abs().max().item()) > 0.0
        for name, p in bridge.named_parameters()
        if "alpha_mem" not in name
    )
    assert other_nonzero is True
