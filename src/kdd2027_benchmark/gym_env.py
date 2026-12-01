"""Single-episode Gymnasium interface to the public repaired POMDP.

Observations are a Dict of float32 observations and recency, a binary mask,
and discrete previous_action and step. Info exposes a binary action_mask.
Actions outside frozen support raise ValueError. The simulator's horizon and
early termination both produce terminated=True. The final observation has
zero values, an empty mask, incremented recency, and the last action.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from .full_direct_evaluator import _dense_realization
from .full_suite import ENVIRONMENT_SEEDS, PROFILES
from .public_controlled import controlled_environment, initial_previous_actions


def register_environments() -> None:
    for profile in PROFILES:
        gym.register(
            id=f"ehrdyn/{profile}-v0",
            entry_point="kdd2027_benchmark.gym_env:ControlledEnv",
            kwargs={"profile": profile},
        )


class ControlledEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, profile: str, environment_seed: int = ENVIRONMENT_SEEDS[0]):
        self.benchmark = controlled_environment(profile, environment_seed)
        env = self.benchmark
        self.action_space = gym.spaces.Discrete(env.contract.action_count)
        shape = (env.contract.feature_dim,)
        self.observation_space = gym.spaces.Dict({
            "observations": gym.spaces.Box(-np.inf, np.inf, shape, dtype=np.float32),
            "mask": gym.spaces.MultiBinary(shape[0]),
            "recency": gym.spaces.Box(0, env.horizon + 1, shape, dtype=np.float32),
            "previous_action": gym.spaces.Discrete(env.contract.action_count),
            "step": gym.spaces.Discrete(env.horizon + 1),
        })
        self._action_mask = np.zeros(env.contract.action_count, dtype=np.int8)
        self._action_mask[env.supported] = 1
        self._terminated = True

    def _observation(self) -> tuple[dict, dict]:
        if self._terminated:
            observation = np.zeros_like(self._recency[0])
            mask = np.zeros_like(self._mask[0], dtype=np.int8)
            recency = self._recency[0] + 1.0
        else:
            observation_batch, self._mask, self._recency = self.benchmark._emit(
                self._states, self._subtypes, self._mask, self._recency, self._pending,
                self._streams["noise"][:, self._step], self._streams["mask_u"][:, self._step],
            )
            observation = observation_batch[0]
            mask = self._mask[0].astype(np.int8)
            recency = self._recency[0].copy()
        return {
            "observations": observation,
            "mask": mask,
            "recency": recency,
            "previous_action": int(self._pending[0]),
            "step": self._step,
        }, {"action_mask": self._action_mask.copy()}

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        super().reset(seed=seed)
        env = self.benchmark
        stream_seed = int(self.np_random.integers(0, 2**63)) if seed is None else int(seed)
        self._streams = env._streams(1, stream_seed)
        self._states = env._draw(env.initial_state_probability[None, :], self._streams["state_u"])
        self._subtypes = env._draw(env.subtype_prevalence[None, :], self._streams["subtype_u"])
        self._pending = initial_previous_actions(env, self._streams["prior_u"])
        self._mask = np.ones((1, env.contract.feature_dim), dtype=bool)
        self._recency = np.zeros(self._mask.shape, dtype=np.float32)
        self._step = 0
        self._terminated = False
        return self._observation()

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        if self._terminated:
            raise gym.error.ResetNeeded("Call reset before stepping a new episode.")
        if not self.action_space.contains(action) or not self._action_mask[int(action)]:
            raise ValueError(f"Unsupported action {action!r}. Select an action from info['action_mask'].")
        env = self.benchmark
        step = self._step
        action_row = np.asarray([int(action)], dtype=np.int16)
        indices = (self._states, self._subtypes, self._pending, action_row)
        next_state = env._draw(env.transition[indices], self._streams["transition_u"][:, step])
        reward = np.zeros(1)
        for table in env.reward_components.values():
            reward += table[indices]
        reward += _dense_realization(
            env, self._streams, *indices, np.ones(1, dtype=bool), step
        )
        hazard = 1.0 if step == env.horizon - 1 else env.contract.termination_hazards[step]
        self._terminated = bool(self._streams["termination_u"][0, step] < hazard)
        if self._terminated and env.contract.primary_reward_type == "terminal":
            death = self._streams["outcome_u"][:, step] < env.death_probability(next_state)
            reward += np.where(
                death, env.contract.terminal_reward_minimum, env.contract.terminal_reward_maximum
            )
        self._states, self._pending = next_state, action_row
        self._step += 1
        observation, info = self._observation()
        return observation, float(reward[0]), self._terminated, False, info
