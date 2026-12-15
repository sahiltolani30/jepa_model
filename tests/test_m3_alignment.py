"""Spec-driven M3.2 tests for k=0 retrieval alignment, k>=1 diagnostics, and Mode-1 freeze."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from acwl.memory.episodic import EpisodicMemoryStore
from acwl.memory.keys import compute_outcome_delta, project_spatial_key
from acwl.memory.retriever import MemoryQueryMetadata, MemoryRetriever
from acwl.models.memory_bridge import MemoryConditionedBridge
from acwl.models.memory_world_model import MemoryAugmentedWorldModel
from acwl.models.world_model import WorldModel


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


def _populate_single_record(
    store: EpisodicMemoryStore,
    base_model: WorldModel,
    obs_cur: torch.Tensor,
    obs_next: torch.Tensor,
    action: int = 1,
    episode_id: int = 0,
    step_id: int = 0,
) -> torch.Tensor:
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
        episode_key=("MiniGrid-DoorKey-5x5-v0", "run_train", episode_id),
        step_id=step_id,
        starting_state_id="start_0",
        obs_frame_id=f"ep_train_{episode_id}:{step_id}",
        next_obs_frame_id=f"ep_train_{episode_id}:{step_id + 1}",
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
    return state_key


def _make_query_meta(
    *,
    batch_size: int,
    split_tag: str,
    prefix: str,
    anchor_step: int = 5,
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


def test_k0_query_matches_stored_state_key_cosine_alignment() -> None:
    """At k=0, query_k0(o_t) aligns with stored state_key(o_t) with cos >= 0.999999."""
    torch.manual_seed(7)
    base_model = _build_small_world_model(num_actions=4, latent_dim=32)
    base_model.eval()

    store = EpisodicMemoryStore(
        capacity=16,
        key_grid_size=2,
        value_grid_size=2,
        latent_dim=32,
        num_actions=4,
        allow_online_records=False,
    )
    obs_cur = torch.randint(0, 256, (1, 32, 32, 3), dtype=torch.uint8)
    obs_next = torch.randint(0, 256, (1, 32, 32, 3), dtype=torch.uint8)
    stored_key = _populate_single_record(store, base_model, obs_cur, obs_next, action=2)

    retriever = MemoryRetriever(store, top_m=4, sim_floor=0.0, require_exact_action=True)
    bridge = MemoryConditionedBridge(latent_dim=32, num_heads=4, num_mem_tokens=4)
    m3_model = MemoryAugmentedWorldModel(
        base_model, bridge, retriever, key_grid_size=2, value_grid_size=2
    )
    m3_model.eval()

    # Compute k=0 query key using the exact contract
    grid_shape = base_model.online_encoder.grid_shape(32, 32)
    with torch.no_grad():
        q_k0 = project_spatial_key(base_model.encode_target(obs_cur), grid_shape, 2)[0]
    cos_sim = float(F.cosine_similarity(q_k0.unsqueeze(0), stored_key.unsqueeze(0)).item())
    assert cos_sim >= 0.999999

    query_meta = _make_query_meta(batch_size=1, split_tag="val", prefix="ep_val_a", anchor_step=5)
    out = m3_model(
        context_obs_hwc=obs_cur.unsqueeze(1),
        rollout_actions=torch.tensor([[2, 1]], dtype=torch.long),
        query_meta=query_meta,
    )
    assert bool(out.retrieval_hit_mask[0, 0].item()) is True
    assert float(out.max_similarity[0, 0].item()) >= 0.999999


def test_k_ge_1_alignment_diagnostic_vs_random_baseline() -> None:
    """k >= 1 remains locked (no retrieval/bridge) while diagnostic alignment is measurable."""
    torch.manual_seed(11)
    base_model = _build_small_world_model(num_actions=4, latent_dim=32)
    store = EpisodicMemoryStore(
        capacity=16,
        key_grid_size=2,
        value_grid_size=2,
        latent_dim=32,
        num_actions=4,
    )
    obs_seq = torch.randint(0, 256, (1, 5, 32, 32, 3), dtype=torch.uint8)
    _populate_single_record(store, base_model, obs_seq[:, 0], obs_seq[:, 1], action=1)

    retriever = MemoryRetriever(store, top_m=2, sim_floor=-1.0)
    bridge = MemoryConditionedBridge(latent_dim=32, num_heads=4, num_mem_tokens=4)
    m3_model = MemoryAugmentedWorldModel(
        base_model, bridge, retriever, key_grid_size=2, value_grid_size=2
    )
    m3_model.eval()

    query_meta = _make_query_meta(batch_size=1, split_tag="val", prefix="ep_val_b", anchor_step=1)
    out = m3_model(
        context_obs_hwc=obs_seq[:, :1],
        rollout_actions=torch.tensor([[1, 2, 3, 0]], dtype=torch.long),
        target_obs_hwc=obs_seq[:, 1:],
        query_meta=query_meta,
    )
    # k0_only lock: k >= 1 has zero gate, zero hit mask, zero similarity
    assert torch.equal(out.gate_values[:, 1:], torch.zeros(1, 3))
    assert torch.equal(out.retrieval_hit_mask[:, 1:], torch.zeros(1, 3, dtype=torch.bool))
    assert torch.equal(out.max_similarity[:, 1:], torch.zeros(1, 3))

    # Diagnostic k >= 1 spatial key alignment vs random unit-norm baseline
    assert out.target_latents is not None
    grid_shape = base_model.online_encoder.grid_shape(32, 32)
    pred_k = project_spatial_key(out.pred_latents[0, 1:], grid_shape, 2)
    tgt_k = project_spatial_key(out.target_latents[0, 1:], grid_shape, 2)
    rand_k = F.normalize(torch.randn_like(pred_k), dim=-1)
    model_cos = F.cosine_similarity(pred_k, tgt_k, dim=-1)
    rand_cos = F.cosine_similarity(rand_k, tgt_k, dim=-1)
    assert torch.isfinite(model_cos).all()
    assert torch.isfinite(rand_cos).all()


def test_mode1_target_encoder_frozen_and_ema_update_noop() -> None:
    """Mode-1 keeps base_model and target_encoder frozen with grad=None and ema_update() == 0.0."""
    torch.manual_seed(13)
    base_model = _build_small_world_model(num_actions=4, latent_dim=32)
    store = EpisodicMemoryStore(
        capacity=16,
        key_grid_size=2,
        value_grid_size=2,
        latent_dim=32,
        num_actions=4,
    )
    obs = torch.randint(0, 256, (2, 1, 32, 32, 3), dtype=torch.uint8)
    _populate_single_record(store, base_model, obs[:1, 0], obs[1:2, 0], action=0)

    retriever = MemoryRetriever(store, top_m=2, sim_floor=-1.0)
    bridge = MemoryConditionedBridge(
        latent_dim=32, num_heads=4, num_mem_tokens=4, init_alpha_mem=0.0
    )
    m3_model = MemoryAugmentedWorldModel(
        base_model, bridge, retriever, key_grid_size=2, value_grid_size=2, freeze_base_model=True
    )

    # Calling train(True) must keep base_model and target_encoder in eval() and frozen
    m3_model.train(True)
    assert m3_model.training is True
    assert m3_model.base_model.training is False
    assert m3_model.base_model.target_encoder.training is False
    assert m3_model.bridge.training is True

    for p in m3_model.base_model.parameters():
        assert p.requires_grad is False

    bridge_param_ids = {id(p) for p in m3_model.bridge.parameters()}
    online_param_ids = {id(p) for p in m3_model.online_parameters()}
    assert online_param_ids == bridge_param_ids

    target_before = [p.detach().clone() for p in m3_model.base_model.target_encoder.parameters()]

    query_meta = _make_query_meta(batch_size=2, split_tag="train", prefix="ep_tr", anchor_step=2)
    out = m3_model(
        context_obs_hwc=obs,
        rollout_actions=torch.tensor([[0, 1], [0, 2]], dtype=torch.long),
        query_meta=query_meta,
    )
    loss = out.pred_latents.pow(2).mean()
    loss.backward()

    for p in m3_model.base_model.parameters():
        assert p.grad is None

    assert m3_model.ema_update() == 0.0
    for p_before, p_after in zip(
        target_before, m3_model.base_model.target_encoder.parameters(), strict=True
    ):
        assert torch.equal(p_before, p_after)
