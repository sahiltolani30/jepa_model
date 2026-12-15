"""CPU and Apple MPS numerical safety tests for M3 masked softmax and retrieval."""

from __future__ import annotations

import math

import pytest
import torch

from acwl.memory import (
    EpisodicMemoryStore,
    MemoryQueryMetadata,
    MemoryRetriever,
    RetrievedMemoryBatch,
    SurpriseScorer,
    compute_outcome_delta,
    project_spatial_key,
    safe_masked_softmax,
)

_DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(),
            reason="MPS backend not available",
        ),
    ),
]


def _safe_masked_softmax_ref64(
    logits_f32: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    dim: int = -1,
    eps: float = 1e-12,
    requires_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute reference masked softmax on CPU in float64 from the exact float32 tensor."""
    norm_dim = dim if dim >= 0 else logits_f32.ndim + dim
    logits_64 = logits_f32.detach().cpu().to(dtype=torch.float64)
    if requires_grad:
        logits_64 = logits_64.requires_grad_(True)
    mask_cpu = valid_mask.detach().cpu()

    if logits_64.shape[norm_dim] == 0:
        out = logits_64 * 0.0
        return out, logits_64

    has_valid = mask_cpu.any(dim=norm_dim, keepdim=True)
    floor = torch.full_like(logits_64, torch.finfo(torch.float64).min)
    row_max = torch.where(mask_cpu, logits_64, floor).max(dim=norm_dim, keepdim=True).values
    max_val = torch.where(has_valid, row_max, torch.zeros_like(row_max))
    clean = torch.where(mask_cpu, logits_64, torch.zeros_like(logits_64))
    shifted = torch.where(mask_cpu, clean - max_val.detach(), torch.zeros_like(logits_64))
    exp_vals = torch.exp(shifted) * mask_cpu.to(dtype=torch.float64)
    denom = exp_vals.sum(dim=norm_dim, keepdim=True).clamp_min(eps)
    out = torch.where(has_valid, exp_vals / denom, torch.zeros_like(logits_64))
    return out, (logits_64 if requires_grad else None)


def _assert_same_device(actual: torch.device, expected: torch.device) -> None:
    assert actual.type == expected.type
    if expected.index is not None:
        assert actual.index == expected.index


@pytest.mark.parametrize("device_str", _DEVICES)
def test_safe_masked_softmax_extreme_positive_and_negative_logits(device_str: str) -> None:
    """V3.2 R5: representable float32 extreme logits match CPU float64 reference in fwd and bwd."""
    device = torch.device(device_str)

    cases = [
        # Large positive (> log(finfo.max) ~ 88.7) with non-trivial soft probabilities
        (
            [[1000.0, 1001.5, 999.25], [1.0e6, 1.0e6 + 1.0, 1.0e6 - 2.0]],
            [[True, True, True], [True, True, True]],
            False,
        ),
        # Extreme positive magnitude saturation
        (
            [[1.0e30, 1.0e30 * 0.5, 0.0]],
            [[True, True, False]],
            True,
        ),
        # Large negative (< log(tiny) ~ -103.3) with non-trivial soft probabilities
        (
            [[-1000.0, -998.5, -1001.0], [-1.0e6, -1.0e6 + 1.0, -1.0e6 - 2.0]],
            [[True, True, True], [True, True, True]],
            False,
        ),
        # Extreme negative below -1e9 (catches V3's broken -1e9 floor)
        (
            [[-2.0e20, -1.0e20, 5.0]],
            [[True, True, False]],
            True,
        ),
    ]

    for raw_logits, raw_mask, check_one_hot in cases:
        logits_base = torch.tensor(raw_logits, dtype=torch.float32, device=device)
        mask = torch.tensor(raw_mask, dtype=torch.bool, device=device)
        for row in range(logits_base.shape[0]):
            valid_vals = logits_base[row][mask[row]].cpu()
            assert torch.unique(valid_vals).numel() >= 2

        logits = logits_base.clone().requires_grad_(True)
        out = safe_masked_softmax(logits, mask, dim=-1)
        _assert_same_device(out.device, device)
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()

        ref_out, ref_in = _safe_masked_softmax_ref64(logits_base, mask, dim=-1, requires_grad=True)
        assert torch.allclose(out.detach().cpu(), ref_out.detach().to(torch.float32), atol=1e-6, rtol=1e-5)

        if check_one_hot:
            # Row 0 valid entries are [-2e20, -1e20] -> [0.0, 1.0] or [1e30, 0.5e30] -> [1.0, 0.0]
            assert torch.isclose(out[0, mask[0]].sum().cpu(), torch.tensor(1.0), atol=1e-6)
            assert torch.equal(out[0, ~mask[0]].cpu(), torch.zeros((~mask[0]).sum(), dtype=torch.float32))

        grad_weights = torch.tensor(
            [[0.3, 1.7, -0.5] for _ in range(logits_base.shape[0])],
            dtype=torch.float32,
            device=device,
        )
        (out * grad_weights).sum().backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
        assert torch.equal(logits.grad[~mask].cpu(), torch.zeros((~mask).sum(), dtype=torch.float32))

        assert ref_in is not None
        (ref_out * grad_weights.cpu().to(torch.float64)).sum().backward()
        assert ref_in.grad is not None
        assert torch.allclose(
            logits.grad.cpu(),
            ref_in.grad.to(torch.float32),
            atol=1e-5,
            rtol=1e-4,
        )


@pytest.mark.parametrize("device_str", _DEVICES)
def test_safe_masked_softmax_dirty_invalid_slots_and_mixed_validity(device_str: str) -> None:
    """Dirty -inf/+inf/NaN in invalid slots and all-False rows yield finite zero-grad outputs."""
    device = torch.device(device_str)
    logits = torch.tensor(
        [
            [2.0, float("-inf"), 0.5, float("nan")],
            [float("nan"), 3.25, float("+inf"), float("-inf")],
            [float("-inf"), float("nan"), float("+inf"), -1.0],
        ],
        dtype=torch.float32,
        device=device,
    ).requires_grad_(True)
    valid_mask = torch.tensor(
        [
            [True, False, True, False],
            [False, True, False, False],
            [False, False, False, False],
        ],
        dtype=torch.bool,
        device=device,
    )

    out = safe_masked_softmax(logits, valid_mask, dim=-1)
    assert torch.isfinite(out).all()
    _assert_same_device(out.device, device)

    # Row 0: valid softmax over [2.0, 0.5]
    ref_out, _ = _safe_masked_softmax_ref64(logits.detach(), valid_mask, dim=-1)
    assert torch.allclose(out.detach().cpu(), ref_out.to(torch.float32), atol=1e-6, rtol=1e-5)
    # Row 1: single valid slot -> exact 1.0
    assert torch.isclose(out[1, 1].cpu(), torch.tensor(1.0), atol=1e-6)
    # Row 2: all-invalid -> exact 0.0
    assert torch.equal(out[2].cpu(), torch.zeros(4, dtype=torch.float32))

    grad_weights = torch.tensor(
        [
            [1.5, 99.0, -0.5, -50.0],
            [10.0, 2.0, -10.0, 5.0],
            [3.0, -4.0, 5.0, -6.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    (out * grad_weights).sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.equal(logits.grad[~valid_mask].cpu(), torch.zeros((~valid_mask).sum(), dtype=torch.float32))
    assert torch.equal(logits.grad[2].cpu(), torch.zeros(4, dtype=torch.float32))
    # Row 0 valid slots receive non-zero opposite-sign gradients
    assert float(logits.grad[0, 0].abs().item()) > 0.0
    assert torch.isclose(logits.grad[0].sum().cpu(), torch.tensor(0.0), atol=1e-6)


@pytest.mark.parametrize("device_str", _DEVICES)
def test_safe_masked_softmax_empty_dim_and_non_last_dim(device_str: str) -> None:
    """Empty reduction dim and dim=1 on [B, M, N] execute cleanly without crashes or NaNs."""
    device = torch.device(device_str)

    # Empty dimension
    empty_logits = torch.empty((2, 0), dtype=torch.float32, device=device, requires_grad=True)
    empty_mask = torch.empty((2, 0), dtype=torch.bool, device=device)
    empty_out = safe_masked_softmax(empty_logits, empty_mask, dim=-1)
    assert empty_out.shape == (2, 0)
    _assert_same_device(empty_out.device, device)
    empty_out.sum().backward()
    assert empty_logits.grad is not None
    assert empty_logits.grad.shape == (2, 0)

    # Non-last dim (dim=1 on [B, M, N]) with one all-invalid column
    logits_3d = torch.tensor(
        [
            [[1.0, 2.0], [3.0, -1.0], [float("nan"), 0.5]],
            [[0.0, float("-inf")], [1.0, float("nan")], [2.0, float("+inf")]],
        ],
        dtype=torch.float32,
        device=device,
    ).requires_grad_(True)
    mask_3d = torch.tensor(
        [
            [[True, True], [True, True], [False, True]],
            [[True, False], [False, False], [True, False]],
        ],
        dtype=torch.bool,
        device=device,
    )
    out_3d = safe_masked_softmax(logits_3d, mask_3d, dim=1)
    assert torch.isfinite(out_3d).all()
    ref_3d, ref_in = _safe_masked_softmax_ref64(logits_3d.detach(), mask_3d, dim=1, requires_grad=True)
    assert torch.allclose(out_3d.detach().cpu(), ref_3d.detach().to(torch.float32), atol=1e-6, rtol=1e-5)
    # Column (b=1, n=1) is all-False along dim=1 -> exact 0.0
    assert torch.equal(out_3d[1, :, 1].cpu(), torch.zeros(3, dtype=torch.float32))

    weights_3d = torch.tensor(
        [
            [[1.0, -2.0], [0.5, 1.5], [10.0, 0.25]],
            [[-1.0, 3.0], [2.0, 4.0], [1.0, -5.0]],
        ],
        dtype=torch.float32,
        device=device,
    )
    (out_3d * weights_3d).sum().backward()
    assert logits_3d.grad is not None
    assert torch.isfinite(logits_3d.grad).all()
    assert torch.equal(logits_3d.grad[~mask_3d].cpu(), torch.zeros((~mask_3d).sum(), dtype=torch.float32))
    assert ref_in is not None
    (ref_3d * weights_3d.cpu().to(torch.float64)).sum().backward()
    assert ref_in.grad is not None
    assert torch.allclose(logits_3d.grad.cpu(), ref_in.grad.to(torch.float32), atol=1e-5, rtol=1e-4)


def test_safe_masked_softmax_validation_errors() -> None:
    """Validates non-finite valid logits, dtypes, shapes, dims, eps, and device checks."""
    valid = torch.tensor([[True, False]], dtype=torch.bool)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_logits = torch.tensor([[bad_val, 0.0]], dtype=torch.float32)
        with pytest.raises(ValueError):
            safe_masked_softmax(bad_logits, valid)

    with pytest.raises(TypeError):
        safe_masked_softmax([[1.0, 2.0]], valid)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        safe_masked_softmax(torch.tensor([[1, 2]], dtype=torch.int64), valid)
    with pytest.raises(TypeError):
        safe_masked_softmax(torch.tensor([[1.0, 2.0]]), torch.tensor([[1, 0]], dtype=torch.int64))
    with pytest.raises(ValueError):
        safe_masked_softmax(torch.tensor([[1.0, 2.0]]), torch.tensor([True, False]))
    with pytest.raises(ValueError):
        safe_masked_softmax(torch.tensor(1.0), torch.tensor(True))
    with pytest.raises(ValueError):
        safe_masked_softmax(torch.tensor([[1.0, 2.0]]), valid, dim=2)
    with pytest.raises(ValueError):
        safe_masked_softmax(torch.tensor([[1.0, 2.0]]), valid, eps=0.0)
    with pytest.raises(TypeError):
        safe_masked_softmax(torch.tensor([[1.0, 2.0]]), valid, eps=True)  # type: ignore[arg-type]

    if torch.backends.mps.is_available():
        with pytest.raises(ValueError):
            safe_masked_softmax(
                torch.tensor([[1.0, 2.0]], device="mps"),
                valid,
            )


@pytest.mark.parametrize("device_str", _DEVICES)
def test_retriever_empty_store_and_mixed_validity_safety_on_cpu_and_mps(device_str: str) -> None:
    """Empty store, below-sim_floor, and mixed-validity batches produce finite safe outputs."""
    device = torch.device(device_str)
    latent_dim = 16
    key_grid = 2
    val_grid = 2
    key_dim = (key_grid**2) * latent_dim
    num_mem_tokens = val_grid**2

    store = EpisodicMemoryStore(
        capacity=16,
        latent_dim=latent_dim,
        key_grid_size=key_grid,
        value_grid_size=val_grid,
        num_actions=5,
        device=device,
    )
    retriever = MemoryRetriever(store, top_m=4, sim_floor=0.5)

    q_empty = torch.nn.functional.normalize(
        torch.randn((2, key_dim), dtype=torch.float32, device=device), p=2, dim=-1
    )
    meta_empty = MemoryQueryMetadata(
        env_ids=("MiniGrid-DoorKey-5x5-v0", "MiniGrid-DoorKey-5x5-v0"),
        split_tag="val",
        episode_keys=(("MiniGrid-DoorKey-5x5-v0", "r0", 0), ("MiniGrid-DoorKey-5x5-v0", "r0", 1)),
        anchor_steps=torch.tensor([0, 0], dtype=torch.int64, device=device),
        starting_state_ids=(None, None),
        query_frame_ids=("f0", "f1"),
        target_frame_ids=None,
        exclude_exact_clones=False,
    )
    out_empty = retriever.query_step(
        q_empty,
        torch.tensor([1, 2], dtype=torch.int64, device=device),
        torch.tensor([1, 1], dtype=torch.int64, device=device),
        None,
        meta_empty,
    )
    expected_empty = RetrievedMemoryBatch.empty(2, 4, num_mem_tokens, latent_dim, device=device)
    _assert_same_device(out_empty.outcome_deltas.device, device)
    assert torch.equal(out_empty.outcome_deltas, expected_empty.outcome_deltas)
    assert torch.equal(out_empty.weights, expected_empty.weights)
    assert torch.equal(out_empty.valid_mask, expected_empty.valid_mask)
    assert torch.equal(out_empty.max_similarity, expected_empty.max_similarity)
    assert torch.equal(out_empty.mean_surprise, expected_empty.mean_surprise)
    assert torch.equal(out_empty.retrieved_indices, expected_empty.retrieved_indices)

    # Populate store with one orthogonal key along dimension 0
    k0 = torch.zeros(key_dim, dtype=torch.float32)
    k0[0] = 1.0
    delta0 = torch.ones((num_mem_tokens, latent_dim), dtype=torch.float32) * 0.25
    status = store.add(
        env_id="MiniGrid-DoorKey-5x5-v0",
        split_tag="train",
        episode_key=("MiniGrid-DoorKey-5x5-v0", "train_run", 0),
        step_id=0,
        starting_state_id="s_train",
        obs_frame_id="obs_0",
        next_obs_frame_id="obs_1",
        state_key=k0,
        action_token=1,
        action_repeat=1,
        outcome_delta_compact=delta0,
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=0.1,
        surprise=1.2,
        salience=0.2,
        encoder_step=0,
        current_step=1,
    )
    assert status == "inserted"

    # Mixed batch: row 0 matches k0, row 1 is orthogonal (below sim_floor), row 2 matches k0 but wrong action
    q1 = torch.zeros(key_dim, dtype=torch.float32)
    q1[1] = 1.0
    queries = torch.stack([k0, q1, k0], dim=0).to(device=device)
    meta_mix = MemoryQueryMetadata(
        env_ids=("MiniGrid-DoorKey-5x5-v0",) * 3,
        split_tag="val",
        episode_keys=(
            ("MiniGrid-DoorKey-5x5-v0", "val_run", 0),
            ("MiniGrid-DoorKey-5x5-v0", "val_run", 1),
            ("MiniGrid-DoorKey-5x5-v0", "val_run", 2),
        ),
        anchor_steps=torch.tensor([0, 0, 0], dtype=torch.int64, device=device),
        starting_state_ids=("s_val0", "s_val1", "s_val2"),
        query_frame_ids=("qv0", "qv1", "qv2"),
        target_frame_ids=None,
        exclude_exact_clones=False,
    )
    out_mix = retriever.query_step(
        queries,
        torch.tensor([1, 1, 2], dtype=torch.int64, device=device),
        torch.tensor([1, 1, 1], dtype=torch.int64, device=device),
        None,
        meta_mix,
    )
    _assert_same_device(out_mix.valid_mask.device, device)
    assert bool(out_mix.valid_mask[0, 0].item()) is True
    assert bool(out_mix.valid_mask[0, 1:].any().item()) is False
    assert math.isclose(float(out_mix.weights[0].sum().item()), 1.0, abs_tol=1e-5)
    assert math.isclose(float(out_mix.max_similarity[0].item()), 1.0, abs_tol=1e-5)
    assert math.isclose(float(out_mix.mean_surprise[0].item()), 1.2, abs_tol=1e-5)
    for invalid_row in (1, 2):
        assert bool(out_mix.valid_mask[invalid_row].any().item()) is False
        assert torch.equal(out_mix.weights[invalid_row].cpu(), torch.zeros(4, dtype=torch.float32))
        assert float(out_mix.max_similarity[invalid_row].item()) == 0.0
        assert float(out_mix.mean_surprise[invalid_row].item()) == 0.0
        assert torch.equal(out_mix.retrieved_indices[invalid_row].cpu(), torch.full((4,), -1, dtype=torch.int64))


def test_memory_ops_and_surprise_never_allocate_float64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify M3 memory keys, surprise, store, and retriever do not cast tensors to float64."""
    seen_dtypes: list[torch.dtype] = []
    orig_to = torch.Tensor.to

    def spy_to(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        dtype_arg = kwargs.get("dtype")
        if dtype_arg is None and len(args) == 1 and isinstance(args[0], torch.dtype):
            dtype_arg = args[0]
        if dtype_arg is not None:
            seen_dtypes.append(dtype_arg)
            if dtype_arg == torch.float64:
                raise TypeError("Forbidden float64 cast in M3 memory ops")
        return orig_to(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch.Tensor, "to", spy_to)

    tokens_cur = torch.randn((2, 16, 8), dtype=torch.float32)
    tokens_next = torch.randn((2, 16, 8), dtype=torch.float32)
    tokens_pred = torch.randn((2, 16, 8), dtype=torch.float32)

    keys = project_spatial_key(tokens_cur, (4, 4), 2)
    deltas, _ = compute_outcome_delta(tokens_cur, tokens_next, (4, 4), value_grid_size=2)

    scorer = SurpriseScorer()
    s_res = scorer.score(tokens_pred, tokens_next, tokens_cur, env_id="MiniGrid-DoorKey-5x5-v0", update_stats=True)
    assert torch.isfinite(s_res.surprise).all()

    store = EpisodicMemoryStore(capacity=8, latent_dim=8, key_grid_size=2, value_grid_size=2, num_actions=4)
    store.add(
        env_id="MiniGrid-DoorKey-5x5-v0",
        split_tag="train",
        episode_key=("MiniGrid-DoorKey-5x5-v0", "r0", 0),
        step_id=0,
        starting_state_id=None,
        obs_frame_id="f0",
        next_obs_frame_id="f1",
        state_key=keys[0],
        action_token=0,
        action_repeat=1,
        outcome_delta_compact=deltas[0],
        reward=0.0,
        terminated=False,
        truncated=False,
        pred_error=float(s_res.pred_error[0].item()),
        surprise=float(s_res.surprise[0].item()),
        salience=float(s_res.salience[0].item()),
        encoder_step=0,
        current_step=1,
    )
    retriever = MemoryRetriever(store, top_m=2)
    meta = MemoryQueryMetadata(
        env_ids=("MiniGrid-DoorKey-5x5-v0",),
        split_tag="val",
        episode_keys=(("MiniGrid-DoorKey-5x5-v0", "r1", 0),),
        anchor_steps=torch.tensor([0], dtype=torch.int64),
        starting_state_ids=(None,),
        query_frame_ids=("f_q",),
        target_frame_ids=None,
        exclude_exact_clones=False,
    )
    batch = retriever.query_step(
        keys[:1],
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        None,
        meta,
    )
    assert bool(batch.valid_mask[0, 0].item()) is True
    assert torch.float64 not in seen_dtypes
