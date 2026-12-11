"""Random-agent rollout collection and config-driven execution."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from acwl.agents.random_agent import RandomAgent
from acwl.config import EnvConfig, ExperimentConfig
from acwl.contracts.types import EpisodeSummary
from acwl.data.storage import EpisodeReplayStore
from acwl.envs.base import GymnasiumPixelAdapter
from acwl.envs.minigrid_env import MiniGridPixelAdapter
from acwl.envs.toy_env import ToyEnvAdapter
from acwl.logging_utils import configure_logging, save_run_metadata
from acwl.seeding import seed_everything


def build_env_adapter(cfg: EnvConfig) -> GymnasiumPixelAdapter:
    """Instantiate the configured environment adapter."""
    if cfg.backend == "toy":
        return ToyEnvAdapter(
            env_id=cfg.env_id,
            grid_size=cfg.grid_size,
            max_steps=cfg.max_steps,
            include_goal=cfg.include_goal,
            collect_diagnostics=cfg.collect_diagnostics,
            action_repeat=cfg.action_repeat,
        )
    if cfg.backend == "minigrid":
        return MiniGridPixelAdapter(
            env_id=cfg.env_id,
            max_steps=cfg.max_steps,
            include_goal=cfg.include_goal,
            collect_diagnostics=cfg.collect_diagnostics,
            action_repeat=cfg.action_repeat,
        )
    raise ValueError(f"Unsupported backend: {cfg.backend}")


class RolloutCollector:
    """Collect pixel-only episode trajectories using an isolated agent and replay store."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("acwl.collector")

    def collect_episodes(
        self,
        adapter: GymnasiumPixelAdapter,
        agent: RandomAgent,
        store: EpisodeReplayStore,
        *,
        num_episodes: int,
        base_seed: int = 0,
        run_id: str | None = None,
        save: bool = True,
    ) -> list[EpisodeSummary]:
        """Collect complete episodes while strictly respecting episode boundaries."""
        if num_episodes < 1:
            raise ValueError(f"num_episodes must be >= 1, got {num_episodes}")
        if run_id is None:
            resolved_run_id = f"run_{uuid.uuid4().hex[:12]}"
        elif not isinstance(run_id, str) or not run_id:
            raise ValueError("run_id must be a non-empty string")
        else:
            resolved_run_id = run_id

        summaries: list[EpisodeSummary] = []
        for ep_idx in range(num_episodes):
            ep_seed = base_seed + ep_idx
            reset_res = adapter.reset(seed=ep_seed, episode_id=ep_idx)
            obs = reset_res.observation

            total_reward = 0.0
            num_steps = 0
            terminated = False
            truncated = False

            while True:
                action_token = agent.act(obs)
                native_action = adapter.action_space_spec.to_native(action_token)
                step_res = adapter.step(action_token)

                store.add_transition(
                    env_id=adapter.env_id,
                    run_id=resolved_run_id,
                    episode_id=obs.episode_id,
                    step_id=obs.step_id,
                    seed=ep_seed,
                    obs_rgb=obs.rgb,
                    next_obs_rgb=step_res.observation.rgb,
                    action_native=native_action,
                    action_token=action_token,
                    action_repeat=getattr(step_res, "action_repeat", adapter.action_repeat),
                    reward=step_res.reward,
                    terminated=step_res.terminated,
                    truncated=step_res.truncated,
                    goal=obs.goal,
                )

                total_reward += step_res.reward
                num_steps += 1
                terminated = step_res.terminated
                truncated = step_res.truncated
                obs = step_res.observation

                if step_res.episode_ended:
                    break

            summary = EpisodeSummary(
                env_id=adapter.env_id,
                episode_id=ep_idx,
                seed=ep_seed,
                num_steps=num_steps,
                total_reward=total_reward,
                terminated=terminated,
                truncated=truncated,
                goal=obs.goal,
            )
            summaries.append(summary)
            self._logger.info(
                "episode=%d seed=%d steps=%d reward=%.4f terminated=%s truncated=%s",
                ep_idx,
                ep_seed,
                num_steps,
                total_reward,
                terminated,
                truncated,
            )

        if save:
            store.save()
        return summaries


def run_rollout_from_config(
    config: ExperimentConfig,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute a seeded random-agent rollout from an ExperimentConfig and persist artifacts."""
    if run_id is None:
        resolved_run_id = f"{config.experiment_name}_{uuid.uuid4().hex[:8]}"
    elif not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string")
    else:
        resolved_run_id = run_id

    out_path = Path(output_dir or config.rollout.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(
        name=f"acwl.{config.experiment_name}",
        log_file=out_path / "rollout.log",
    )
    seed_state = seed_everything(config.seed)

    adapter = build_env_adapter(config.env)
    store = EpisodeReplayStore(out_path / "replay")
    try:
        agent = RandomAgent(
            adapter.action_space_spec,
            seed=config.seed,
            include_goal=config.env.include_goal,
        )
        collector = RolloutCollector(logger=logger)
        summaries = collector.collect_episodes(
            adapter,
            agent,
            store,
            num_episodes=config.rollout.num_episodes,
            base_seed=config.seed,
            run_id=resolved_run_id,
            save=True,
        )
        action_spec_dict = adapter.action_space_spec.to_dict()
        num_transitions = len(store)
    finally:
        store.close()
        adapter.close()

    save_run_metadata(
        out_path,
        config,
        seed_state,
        extra={
            "run_id": resolved_run_id,
            "action_space_spec": action_spec_dict,
            "num_transitions": num_transitions,
            "episodes": [asdict(s) for s in summaries],
        },
    )
    summary_path = out_path / "episodes_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump([asdict(s) for s in summaries], handle, indent=2)

    return {
        "output_dir": str(out_path),
        "run_id": resolved_run_id,
        "num_episodes": len(summaries),
        "num_transitions": len(store),
        "action_space_spec": action_spec_dict,
        "episodes": summaries,
    }
