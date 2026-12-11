"""Atomic checkpoint saving and validated loading for M2 world-model training."""

from __future__ import annotations

import copy
import os
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REQUIRED_CHECKPOINT_KEYS = frozenset(
    {
        "step",
        "world_model_state_dict",
        "optimizer_state_dict",
        "config",
        "split_metadata",
        "rng_state",
    }
)


def _capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(rng_state: dict[str, Any]) -> None:
    if not isinstance(rng_state, dict):
        raise ValueError("Checkpoint 'rng_state' must be a dict")
    for key in ("python", "numpy", "torch"):
        if key not in rng_state:
            raise ValueError(f"Checkpoint 'rng_state' missing required key {key!r}")
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch_state = rng_state["torch"]
    if not isinstance(torch_state, torch.Tensor):
        raise ValueError("Checkpoint rng_state['torch'] must be a torch.Tensor")
    torch.set_rng_state(torch_state.cpu().to(dtype=torch.uint8))
    cuda_state = rng_state.get("torch_cuda")
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)


def save_checkpoint(
    path: str | Path,
    *,
    world_model: Any,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: dict[str, Any],
    split_metadata: dict[str, Any],
    scheduler: Any | None = None,
    extra: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Atomically save model, optimizer, scheduler, metadata, and RNG states to disk."""
    if isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer)):
        raise TypeError(f"step must be an integer, got {type(step).__name__}")
    step_int = int(step)
    if step_int < 0:
        raise ValueError(f"step must be >= 0, got {step_int}")
    if not isinstance(overwrite, bool):
        raise TypeError(f"overwrite must be a bool, got {type(overwrite).__name__}")
    if not isinstance(config, dict):
        raise TypeError(f"config must be a dict, got {type(config).__name__}")
    if not isinstance(split_metadata, dict):
        raise TypeError(f"split_metadata must be a dict, got {type(split_metadata).__name__}")
    if extra is not None and not isinstance(extra, dict):
        raise TypeError(f"extra must be a dict or None, got {type(extra).__name__}")

    target_path = Path(path)
    if target_path.exists() and not overwrite:
        raise FileExistsError(
            f"Checkpoint already exists at {target_path}; pass overwrite=True to replace it."
        )

    payload: dict[str, Any] = {
        "checkpoint_version": 1,
        "step": step_int,
        "world_model_state_dict": world_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "config": copy.deepcopy(config),
        "split_metadata": copy.deepcopy(split_metadata),
        "extra": copy.deepcopy(extra) if extra is not None else None,
        "rng_state": _capture_rng_state(),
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


def _validate_state_dict_compatibility(
    world_model: Any,
    ckpt_state_dict: Any,
) -> None:
    if not isinstance(ckpt_state_dict, dict):
        raise ValueError("Checkpoint 'world_model_state_dict' must be a dict")
    model_sd = world_model.state_dict()
    expected_keys = set(model_sd.keys())
    actual_keys = set(ckpt_state_dict.keys())
    if expected_keys != actual_keys:
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"Incompatible world_model state_dict keys: missing={missing}, unexpected={unexpected}"
        )
    for key in sorted(expected_keys):
        expected_val = model_sd[key]
        actual_val = ckpt_state_dict[key]
        if not isinstance(actual_val, torch.Tensor):
            raise ValueError(f"Checkpoint parameter {key!r} is not a torch.Tensor")
        if expected_val.shape != actual_val.shape:
            raise ValueError(
                f"Shape mismatch for parameter {key!r}: "
                f"expected {tuple(expected_val.shape)}, got {tuple(actual_val.shape)}"
            )


def _validate_optimizer_state_compatibility(
    optimizer: torch.optim.Optimizer,
    opt_state_dict: Any,
) -> None:
    if not isinstance(opt_state_dict, dict):
        raise ValueError("Checkpoint 'optimizer_state_dict' must be a dict")
    if "param_groups" not in opt_state_dict or "state" not in opt_state_dict:
        raise ValueError("Checkpoint 'optimizer_state_dict' missing 'param_groups' or 'state'")
    cur_groups = optimizer.state_dict()["param_groups"]
    ckpt_groups = opt_state_dict["param_groups"]
    if len(cur_groups) != len(ckpt_groups):
        raise ValueError(
            f"Optimizer param_group count mismatch: expected {len(cur_groups)}, got {len(ckpt_groups)}"
        )
    for idx, (cur_g, ckpt_g) in enumerate(zip(cur_groups, ckpt_groups, strict=True)):
        if len(cur_g["params"]) != len(ckpt_g["params"]):
            raise ValueError(
                f"Optimizer param count mismatch in group {idx}: "
                f"expected {len(cur_g['params'])}, got {len(ckpt_g['params'])}"
            )


def load_checkpoint(
    path: str | Path,
    *,
    world_model: Any,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Validate and load a checkpoint into ``world_model`` and optional optimizer/scheduler."""
    if not isinstance(restore_rng, bool):
        raise TypeError(f"restore_rng must be a bool, got {type(restore_rng).__name__}")
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint at {ckpt_path} must deserialize to a dict")

    missing_keys = sorted(_REQUIRED_CHECKPOINT_KEYS - set(payload.keys()))
    if missing_keys:
        raise ValueError(f"Checkpoint missing required keys: {missing_keys}")

    step_val = payload["step"]
    if isinstance(step_val, bool) or not isinstance(step_val, int) or step_val < 0:
        raise ValueError(f"Invalid checkpoint step: {step_val!r}")
    if not isinstance(payload["config"], dict):
        raise ValueError("Checkpoint 'config' must be a dict")
    if not isinstance(payload["split_metadata"], dict):
        raise ValueError("Checkpoint 'split_metadata' must be a dict")

    # Validate compatibility completely before mutating any live state.
    _validate_state_dict_compatibility(world_model, payload["world_model_state_dict"])
    if optimizer is not None:
        _validate_optimizer_state_compatibility(optimizer, payload["optimizer_state_dict"])
    if scheduler is not None:
        if payload.get("scheduler_state_dict") is None:
            raise ValueError("Checkpoint does not contain 'scheduler_state_dict' to restore")
        if not isinstance(payload["scheduler_state_dict"], dict):
            raise ValueError("Checkpoint 'scheduler_state_dict' must be a dict")
    if restore_rng:
        rng_state = payload["rng_state"]
        if not isinstance(rng_state, dict):
            raise ValueError("Checkpoint 'rng_state' must be a dict")
        for key in ("python", "numpy", "torch"):
            if key not in rng_state:
                raise ValueError(f"Checkpoint 'rng_state' missing required key {key!r}")

    # Apply validated states.
    world_model.load_state_dict(payload["world_model_state_dict"], strict=True)
    target_enc = getattr(world_model, "target_encoder", None)
    if isinstance(target_enc, torch.nn.Module):
        target_enc.requires_grad_(False)
        target_enc.eval()

    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if restore_rng:
        _restore_rng_state(payload["rng_state"])

    return {
        "checkpoint_version": payload.get("checkpoint_version", 1),
        "step": step_val,
        "config": copy.deepcopy(payload["config"]),
        "split_metadata": copy.deepcopy(payload["split_metadata"]),
        "extra": copy.deepcopy(payload.get("extra")),
        "rng_restored": restore_rng,
    }
