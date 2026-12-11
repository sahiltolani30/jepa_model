"""Structured logging and experiment metadata persistence utilities."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from acwl.config import ExperimentConfig
from acwl.seeding import SeedState


def get_git_revision(repo_root: Path | None = None) -> str | None:
    """Return the current git commit SHA if available."""
    cwd = repo_root or Path(__file__).resolve().parents[2]
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return output.strip()
    except Exception:
        return None


def configure_logging(
    name: str = "acwl",
    log_file: Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure a dedicated logger with console and optional file output."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def save_run_metadata(
    output_dir: str | Path,
    config: ExperimentConfig,
    seed_state: SeedState,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Persist experiment configuration, seed state, and git revision to JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": get_git_revision(),
        "config": config.to_dict(),
        "seed_state": asdict(seed_state),
    }
    if extra:
        metadata["extra"] = extra

    meta_path = out / "run_metadata.json"
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
    return meta_path
