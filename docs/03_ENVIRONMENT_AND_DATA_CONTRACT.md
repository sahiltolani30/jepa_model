# 03 — Environment, Observation and Data Contracts

## 1. Gymnasium boundary

Normalize all environments to the current Gymnasium semantics:

- `reset(seed=...) -> (observation, info)`
- `step(action) -> (observation, reward, terminated, truncated, info)`

Do not use the legacy four-value `done` API inside the core. Add a compatibility adapter for older environments such as legacy Gym implementations. `terminated` and `truncated` must remain distinct.

## 2. Agent-visible observation contract

The pixel-only research track receives only:

```python
@dataclass
class AgentObservation:
    rgb: np.ndarray              # uint8, H x W x 3, RGB order
    env_id: str
    episode_id: int
    step_id: int
    goal: str | None = None      # optional external task instruction, not game rules
    proprioception: np.ndarray | None = None  # disabled in pixel-only benchmark
```

Rules:
- RGB channel order must be explicit and tested.
- No simulator state, object IDs, symbolic tiles, hidden inventories, internal rule tables or future observations.
- `info` is not part of `AgentObservation`.
- Reward and end-of-episode flags are returned through the interaction interface for standard RL learning, not embedded in the image tensor.
- If a task goal is supplied, document it as an external goal, not a discovered mechanic.

## 3. Diagnostic-only channel

Keep simulator diagnostics in a separate type that cannot be passed accidentally to the policy or world model:

```python
@dataclass
class PrivilegedDiagnostics:
    state_vector: np.ndarray | None = None
    object_annotations: list[dict] | None = None
    hidden_rule_id: str | None = None
    achievement_ids: list[str] | None = None
```

This channel is for evaluation, debugging, optional auxiliary-label experiments and controlled intervention setup only. The default training dataset loader must not expose this field to model forward methods. Any privileged auxiliary experiment must be named and ablated separately.

## 4. Step result contract

```python
@dataclass
class EnvStep:
    observation: AgentObservation
    reward: float
    terminated: bool
    truncated: bool
    diagnostics: PrivilegedDiagnostics | None = None
```

Preserve the final observation before autoreset. When `truncated=True`, store the final observation from the just-ended episode separately from the first observation of the next episode.

## 5. Transition storage

Each stored record must contain at least:
- `env_id`, `run_id`, `episode_id`, `step_id`, `seed`;
- current RGB observation and next RGB observation (or content-addressed frame IDs);
- native action plus a normalized/action-token representation;
- reward, `terminated`, `truncated`;
- optional task goal;
- optional action duration/frame repeat;
- schema version and preprocessing version.

Never create training windows across episode boundaries. Multi-step rollouts must be masked at episode ends.

The JSON schema example in `schemas/transition.schema.json` describes metadata. Large images should be stored as compressed binary arrays/records, not base64-expanded JSON in the replay buffer.

## 6. MiniGrid adapter rules

MiniGrid's common observation is a dictionary containing a compact symbolic `image`, direction and mission. The symbolic image is not equivalent to a normal RGB screenshot: it encodes object/color/state. For the primary visual experiment:

- instantiate with `render_mode="rgb_array"`;
- pass only the rendered RGB frame to the model;
- do not pass the structured `observation["image"]`, direction integer or object/state encoding;
- the natural-language mission may be passed only as the externally supplied task goal when that experiment explicitly tests goal-conditioned behavior;
- keep internal object states in diagnostics only.

MiniGrid action spaces commonly use seven discrete actions. Always query and serialize the actual `action_space`; never hardcode an assumed mapping across environments.

## 7. Crafter adapter rules

Crafter's documented interface provides 64x64 RGB observations and 17 categorical actions. Its older Gym-style API may need a compatibility wrapper. The adapter must normalize this to Gymnasium's five-value step API.

Use `CrafterReward-v1` for the reward-conditioned experiment. The environment reward is a legitimate training signal. Do not pass achievement IDs or hidden environment state as observations. For benchmark reporting, report the 22 achievement success rates and the benchmark's geometric-mean score, not only cumulative reward.

## 8. Atari adapter rules

Add only after the MiniGrid/Crafter pipeline is stable. Record exact ALE environment ID, ROM source/licensing requirements, frame skip, action repeat, grayscale/RGB choice, frame stack and sticky-action settings. Results with different wrappers are not directly comparable.

## 9. Drone adapter rules

Use a vision-capable environment variant. If the simulator returns a dictionary with `state`, `rgb`, `depth` and `segmentation`, the pixel-only track must pass only `rgb`. State/depth/segmentation may be used only in explicitly named ablations or diagnostics. Normalize continuous actions using documented bounds; retain the inverse scale for logging. Use a separate continuous action encoder and planner.

## 10. Leakage audit

Every adapter must include a test that:
- verifies the policy-facing object contains only approved keys;
- mutates privileged diagnostics while holding RGB fixed and confirms model inputs are byte-identical;
- checks that future frames cannot be accessed by the acting agent;
- checks that episode/seed metadata is not accidentally concatenated into model inputs;
- checks no train/test episode overlap.
