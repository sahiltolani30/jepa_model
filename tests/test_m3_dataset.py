"""Spec-driven M3.3 tests for M3SequenceBatch and M3ReplaySampler."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from acwl.data.storage import EpisodeReplayStore
from acwl.training.m3_dataset import M3ReplaySampler, M3SequenceBatch


def _make_frame(val: int, height: int = 32, width: int = 32) -> np.ndarray:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[..., 0] = val % 256
    arr[..., 1] = (val * 3 + 7) % 256
    arr[..., 2] = (val * 5 + 13) % 256
    return arr


def _add_episode(
    store: EpisodeReplayStore,
    *,
    env_id: str,
    run_id: str,
    episode_id: int,
    length: int = 6,
    base_val: int = 10,
) -> None:
    frames = [_make_frame(base_val + i) for i in range(length + 1)]
    for step in range(length):
        store.add_transition(
            env_id=env_id,
            run_id=run_id,
            episode_id=episode_id,
            step_id=step,
            seed=100 + episode_id,
            obs_rgb=frames[step],
            next_obs_rgb=frames[step + 1],
            action_native=(step + episode_id) % 4,
            action_token=(step + episode_id) % 4,
            action_repeat=1,
            reward=0.0,
            terminated=(step == length - 1),
            truncated=False,
        )


def _make_valid_batch(*, split_tag: str = "train") -> M3SequenceBatch:
    return M3SequenceBatch(
        context_obs=torch.randint(0, 256, (2, 2, 32, 32, 3), dtype=torch.uint8),
        context_actions=torch.tensor([[1], [2]], dtype=torch.long),
        context_mask=torch.tensor([[False, True], [True, True]], dtype=torch.bool),
        rollout_actions=torch.tensor([[1, 2], [0, 3]], dtype=torch.long),
        action_repeats=torch.tensor([[1, 1], [2, 1]], dtype=torch.long),
        target_obs=torch.randint(0, 256, (2, 2, 32, 32, 3), dtype=torch.uint8),
        valid_mask=torch.tensor([[True, False], [True, True]], dtype=torch.bool),
        terminated=torch.tensor([[True, False], [False, True]], dtype=torch.bool),
        truncated=torch.tensor([[False, False], [False, False]], dtype=torch.bool),
        episode_keys=(("env", "run", 0), ("env", "run", 1)),
        step_ids=torch.tensor([[3, -1], [2, 3]], dtype=torch.long),
        context_obs_frame_ids=(("", "ep0:3"), ("ep1:1", "ep1:2")),
        target_obs_frame_ids=(("ep0:4", ""), ("ep1:3", "ep1:4")),
        starting_state_ids=("s0", "s1"),
        split_tag=split_tag,  # type: ignore[arg-type]
    )


def test_m3_sequence_batch_to_query_metadata_and_device() -> None:
    """to_query_metadata strips targets when for_training=False and rejects non-train for_training=True."""
    train_batch = _make_valid_batch(split_tag="train")
    q_train = train_batch.to_query_metadata(for_training=True)
    assert q_train.split_tag == "train"
    assert torch.equal(q_train.anchor_steps, torch.tensor([3, 2], dtype=torch.long))
    assert q_train.query_frame_ids == ("ep0:3", "ep1:2")
    assert q_train.target_frame_ids == ("ep0:4", "ep1:3")
    assert q_train.exclude_exact_clones is True

    q_eval_from_train = train_batch.to_query_metadata(for_training=False)
    assert q_eval_from_train.target_frame_ids is None
    assert q_eval_from_train.exclude_exact_clones is False

    for non_train in ("val", "test"):
        eval_batch = _make_valid_batch(split_tag=non_train)
        q_eval = eval_batch.to_query_metadata(for_training=False)
        assert q_eval.target_frame_ids is None
        assert q_eval.exclude_exact_clones is False
        with pytest.raises(ValueError):
            eval_batch.to_query_metadata(for_training=True)

    moved = train_batch.to("cpu")
    assert moved.episode_keys == train_batch.episode_keys
    assert moved.split_tag == "train"


def test_m3_sequence_batch_validation_errors() -> None:
    """M3SequenceBatch rejects invalid context_mask[:, -1], action_repeats, step_ids, and split_tag."""
    base = _make_valid_batch(split_tag="train")

    with pytest.raises(ValueError):
        M3SequenceBatch(
            **{
                **base.__dict__,
                "context_mask": torch.tensor([[True, False], [True, True]], dtype=torch.bool),
            }
        )

    with pytest.raises(ValueError):
        M3SequenceBatch(
            **{
                **base.__dict__,
                "action_repeats": torch.tensor([[0, 1], [1, 1]], dtype=torch.long),
            }
        )

    with pytest.raises(ValueError):
        M3SequenceBatch(
            **{
                **base.__dict__,
                "step_ids": torch.tensor([[3, 4], [2, 3]], dtype=torch.long),
            }
        )

    with pytest.raises(ValueError):
        M3SequenceBatch(
            **{
                **base.__dict__,
                "step_ids": torch.tensor([[-1, -1], [2, 3]], dtype=torch.long),
            }
        )

    with pytest.raises(ValueError):
        _make_valid_batch(split_tag="online")


def test_m3_replay_sampler_r4_step_ids_and_split_contamination(tmp_path: Path) -> None:
    """M3ReplaySampler enforces R4 step_ids and raises ValueError on counterfactual split mismatch."""
    store = EpisodeReplayStore(tmp_path / "replay")
    _add_episode(store, env_id="MiniGrid-DoorKey-5x5-v0", run_id="r0", episode_id=0, length=6)
    _add_episode(store, env_id="MiniGrid-DoorKey-5x5-v0", run_id="r0", episode_id=1, length=6)

    sampler = M3ReplaySampler(
        store,
        context_length=2,
        horizon=3,
        split_tag="train",
    )
    assert len(sampler) > 0
    batches = list(sampler.iter_batches(batch_size=2, shuffle=False))
    assert len(batches) >= 1
    for batch in batches:
        assert bool(batch.context_mask[:, -1].all().item()) is True
        assert bool((batch.action_repeats >= 1).all().item()) is True
        assert bool((batch.step_ids[:, 0] >= 0).all().item()) is True
        assert bool((batch.step_ids[~batch.valid_mask] == -1).all().item()) is True
        assert batch.split_tag == "train"

    # Counterfactual index with split mismatch must raise ValueError
    cf_index_path = tmp_path / "cf_index.json"
    cf_index_path.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "env_id": "MiniGrid-DoorKey-5x5-v0",
                        "run_id": "r0",
                        "episode_id": 0,
                        "split": "val",
                        "starting_state_id": "state_0",
                    },
                    {
                        "env_id": "MiniGrid-DoorKey-5x5-v0",
                        "run_id": "r0",
                        "episode_id": 1,
                        "split": "train",
                        "starting_state_id": "state_1",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        M3ReplaySampler(
            store,
            context_length=2,
            horizon=3,
            split_tag="train",
            counterfactual_index_path=cf_index_path,
        )
