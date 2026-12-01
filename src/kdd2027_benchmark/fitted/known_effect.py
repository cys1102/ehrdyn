"""Known-effect variant of the EHR-fitted simulators (EHRDyn 2.3.0).

The frozen source simulator keeps everything it learned from MIMIC-IV except the
action: every action input to the learned transition model and to the reward or
outcome head (history included) is replaced by the calibrated action marginal,
the stationary distribution of the profile's action-transition matrix. Natural
history and rewards therefore no longer carry any action association. The only
action pathway is a specified, state-mediated effect added to the standardized
state update,

    z' = p*c + w*l + gamma * g(a_{t-L}, x_t) * d + sqrt(1 - p^2 - w^2 - gamma^2) * eps,

where d is the unit direction in which the reward head's mean increases (binary
features excluded), tau(s) = clip(0.5 - s/4, 0, 1) is a target action intensity
for the state index s = c . d, and g = 1 - 2 |intensity(a) - tau(s)| in [-1, 1].
A matched action moves the state toward a higher reward-head mean; a mismatched
one moves it away. L is an optional delay in decision steps.

Policies draw actions from their own generator, so at gamma = 0 every policy
returns exactly the same episodes under common random numbers. The effect is a
benchmark specification, not an estimate of a clinical treatment effect.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Callable, Mapping

import numpy as np
import torch

from .kdd248_full_episode import (
    CalibratedRolloutProfile,
    LearnedSourceSimulator,
    ResponseRegime,
    SourceSimulatorComponents,
    TaskShape,
)

OnlinePolicy = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int], np.ndarray]

# State-update weights (persistence, learned change). "default" is the paper's reference
# setting; "upper" is the pooled data-informed calibration bracket reported in the rebuttal.
STATE_UPDATE_WEIGHTS: Mapping[str, Mapping[str, tuple[float, float]]] = {
    "default": {task: (0.55, 0.20) for task in ("sepsis", "respiratory_support", "shock", "aki", "heart_failure")},
    "upper": {"sepsis": (0.85, 0.40), "respiratory_support": (0.85, 0.40), "shock": (0.85, 0.40),
              "aki": (0.85, 0.30), "heart_failure": (0.85, 0.40)},
}
DEFAULT_GAMMA = 0.3
DEFAULT_WEIGHTS = "upper"


def action_intensity(action_dim: int) -> np.ndarray:
    """Mean normalized coordinate of each action class (25 = 5 x 5, 4 = 2 x 2, 2 = binary)."""
    if action_dim == 25:
        first, second = np.divmod(np.arange(25), 5)
        return (first / 4.0 + second / 4.0) / 2.0
    if action_dim == 4:
        first, second = np.divmod(np.arange(4), 2)
        return (first + second) / 2.0
    if action_dim == 2:
        return np.arange(2, dtype=np.float64)
    if action_dim > 1:
        return np.arange(action_dim, dtype=np.float64) / (action_dim - 1)
    raise ValueError(f"unsupported action dimension: {action_dim}")


def stationary_action_marginal(profile: CalibratedRolloutProfile, action_dim: int) -> np.ndarray:
    transition = np.asarray(profile.action_transition_probability, dtype=np.float64)
    vector = np.asarray(profile.initial_action_probability, dtype=np.float64)
    if transition.ndim == 2:
        for _ in range(10_000):
            updated = vector @ transition
            if np.max(np.abs(updated - vector)) < 1e-14:
                break
            vector = updated
    vector = np.clip(vector, 0.0, None)
    if vector.shape != (action_dim,) or not vector.sum() > 0:
        raise RuntimeError("invalid stationary action marginal")
    return vector / vector.sum()


def reward_direction(components: SourceSimulatorComponents, task: TaskShape, profile: CalibratedRolloutProfile) -> np.ndarray:
    """Unit standardized-space direction of increasing reward-head mean (value coefficients only)."""
    weight = components.reward.head.weight.detach().double().cpu().numpy()[0, : task.feature_dim]
    direction = weight * np.asarray(profile.state_scale, dtype=np.float64)
    direction[list(profile.binary_feature_indices)] = 0.0
    norm = float(np.linalg.norm(direction))
    if not norm > 0.0:
        raise RuntimeError("reward head has no continuous value direction")
    return direction / norm


def reweighted_profile(profile: CalibratedRolloutProfile, task: TaskShape, task_name: str, weights: str) -> CalibratedRolloutProfile:
    if weights not in STATE_UPDATE_WEIGHTS:
        raise ValueError(f"unknown state-update weight setting: {weights}")
    persistence, learned = STATE_UPDATE_WEIGHTS[weights].get(task_name, STATE_UPDATE_WEIGHTS[weights]["sepsis"])
    output = dataclasses.replace(profile, persistence_weight=persistence, learned_signal_weight=learned)
    output.validate(task)
    return output


class KnownEffectSimulator(LearnedSourceSimulator):
    """Action-free natural history and rewards plus a specified, optionally delayed action effect."""

    def __init__(
        self,
        task: TaskShape,
        components: SourceSimulatorComponents,
        sensitivity_bound: float = 0.10,
        rollout_profile: CalibratedRolloutProfile | None = None,
        *,
        reward_emission_mode: str,
        gamma: float,
        delay: int = 0,
    ) -> None:
        super().__init__(task, components, sensitivity_bound, rollout_profile, reward_emission_mode=reward_emission_mode)
        profile = self.rollout_profile
        if profile is None:
            raise ValueError("the known-effect simulator requires a calibrated rollout profile")
        gamma = float(gamma)
        if gamma < 0.0 or profile.persistence_weight**2 + profile.learned_signal_weight**2 + gamma**2 >= 1.0:
            raise ValueError("gamma must be nonnegative and leave positive innovation variance")
        if int(delay) < 0:
            raise ValueError("delay must be nonnegative")
        self.gamma = gamma
        self.delay = int(delay)
        self.direction = torch.as_tensor(reward_direction(components, task, profile), dtype=torch.float32)
        self.intensity = torch.as_tensor(action_intensity(task.action_dim), dtype=torch.float32)
        self.marginal = torch.as_tensor(stationary_action_marginal(profile, task.action_dim), dtype=torch.float32)
        self._pending_action: torch.Tensor | None = None
        self._action_queue: list[torch.Tensor] = []

    # Actions never reach the learned components (transition, reward, terminal outcome).
    def _condition_action(self, action: torch.Tensor, regime: ResponseRegime) -> torch.Tensor:
        if regime is not ResponseRegime.OBSERVED:
            raise RuntimeError("the known-effect simulator is defined for the observed regime only")
        self._pending_action = torch.nn.functional.one_hot(action, num_classes=self.task.action_dim).to(torch.float32)
        return self.marginal.expand(len(action), self.task.action_dim).clone()

    def _transition(self, values, masks, recency, actions):
        return super()._transition(values, masks, recency, self.marginal.expand_as(actions).clone())

    def target_intensity(self, current_values: torch.Tensor) -> torch.Tensor:
        profile = self.rollout_profile
        signal = torch.clamp(
            (current_values - torch.as_tensor(profile.state_mean, dtype=torch.float32))
            / torch.as_tensor(profile.state_scale, dtype=torch.float32),
            min=-4.0, max=4.0,
        )
        return torch.clamp(0.5 - (signal @ self.direction) / 4.0, 0.0, 1.0)

    def effect_sign(self, current_values: torch.Tensor, action_one_hot: torch.Tensor) -> torch.Tensor:
        return 1.0 - 2.0 * torch.abs(action_one_hot @ self.intensity - self.target_intensity(current_values))

    def _profile_next_values(self, current_values, next_mean, generator):
        if self._pending_action is None:
            raise RuntimeError("no action recorded before the state update")
        self._action_queue.append(self._pending_action)
        self._pending_action = None
        # Same operations and random-number order as LearnedSourceSimulator._profile_next_values;
        # the additions are the specified effect and the reduced innovation weight.
        profile = self.rollout_profile
        state_mean = torch.as_tensor(profile.state_mean, dtype=torch.float32)
        state_scale = torch.as_tensor(profile.state_scale, dtype=torch.float32)
        center = torch.as_tensor(profile.predicted_delta_center, dtype=torch.float32)
        scale = torch.as_tensor(profile.predicted_delta_scale, dtype=torch.float32)
        current_signal = torch.clamp((current_values - state_mean) / state_scale, min=-4.0, max=4.0)
        learned_signal = torch.tanh(((next_mean - current_values) - center) / scale)
        learned_signal = learned_signal - torch.as_tensor(profile.learned_signal_center, dtype=torch.float32)
        noise = torch.randn(next_mean.shape, generator=generator)
        cholesky = torch.as_tensor(profile.state_correlation_cholesky, dtype=torch.float32)
        correlated_noise = torch.matmul(noise, cholesky.T)
        innovation_weight = math.sqrt(1.0 - profile.persistence_weight**2 - profile.learned_signal_weight**2 - self.gamma**2)
        standardized = (
            profile.persistence_weight * current_signal
            + profile.learned_signal_weight * learned_signal
            + innovation_weight * correlated_noise
        )
        if self.gamma > 0.0 and len(self._action_queue) > self.delay:
            acting = self._action_queue[-1 - self.delay]
            standardized = standardized + self.gamma * self.effect_sign(current_values, acting)[:, None] * self.direction[None, :]
        values = state_mean + state_scale * standardized
        lower = torch.as_tensor(profile.standardized_lower, dtype=torch.float32)
        upper = torch.as_tensor(profile.standardized_upper, dtype=torch.float32)
        values = torch.maximum(torch.minimum(values, upper), lower)
        if profile.binary_feature_indices:
            probability = torch.as_tensor(profile.binary_probability, dtype=torch.float32)
            sampled = torch.rand((len(values), len(profile.binary_feature_indices)), generator=generator) < probability
            for local, feature in enumerate(profile.binary_feature_indices):
                values[:, feature] = torch.where(sampled[:, local], upper[feature], lower[feature])
        return values

    def simulate(self, episodes, seed, response_regime, **kwargs):  # type: ignore[override]
        self._pending_action = None
        self._action_queue = []
        try:
            return super().simulate(episodes, seed, response_regime, **kwargs)
        finally:
            self._pending_action = None
            self._action_queue = []


@dataclasses.dataclass(frozen=True)
class KnownEffectOptions:
    """Known-effect settings for the fitted workflows (gamma None keeps the paper's simulator)."""

    gamma: float = DEFAULT_GAMMA
    delay: int = 0
    weights: str = DEFAULT_WEIGHTS

    def receipt(self) -> dict[str, object]:
        return {"gamma": self.gamma, "delay": self.delay, "state_update_weights": self.weights,
                "action_free_natural_history_and_reward": True}


def known_effect_simulator(
    simulator: LearnedSourceSimulator, task_name: str, *, gamma: float = DEFAULT_GAMMA, delay: int = 0,
    weights: str = DEFAULT_WEIGHTS,
) -> KnownEffectSimulator:
    """Wrap a frozen source simulator's components and profile in the known-effect variant."""
    if simulator.rollout_profile is None:
        raise ValueError("the known-effect simulator requires a calibrated rollout profile")
    profile = reweighted_profile(simulator.rollout_profile, simulator.task, task_name, weights)
    return KnownEffectSimulator(
        simulator.task, simulator.components, simulator.sensitivity_bound, profile,
        reward_emission_mode=simulator.reward_emission_mode, gamma=gamma, delay=delay,
    )


def _greedy(simulator: KnownEffectSimulator, supported: np.ndarray, farthest: bool) -> OnlinePolicy:
    actions = np.flatnonzero(supported)
    intensity = simulator.intensity.numpy()[actions]
    action_dim = simulator.task.action_dim

    def policy(observation, mask, recency, previous, step):
        del mask, recency, previous, step
        target = simulator.target_intensity(torch.as_tensor(observation, dtype=torch.float32)).numpy()
        distance = np.abs(intensity[None, :] - target[:, None])
        chosen = actions[np.argmax(distance, axis=1) if farthest else np.argmin(distance, axis=1)]
        probability = np.zeros((len(observation), action_dim))
        probability[np.arange(len(observation)), chosen] = 1.0
        return probability

    return policy


def oracle_policy(simulator: KnownEffectSimulator, supported: np.ndarray) -> OnlinePolicy:
    """Known-effect oracle: the supported action whose intensity is closest to tau(s). Privileged reference."""
    return _greedy(simulator, supported, farthest=False)


def anti_oracle_policy(simulator: KnownEffectSimulator, supported: np.ndarray) -> OnlinePolicy:
    """The supported action whose intensity is farthest from tau(s). Privileged reference."""
    return _greedy(simulator, supported, farthest=True)


def mixture_policy(first: OnlinePolicy, second: OnlinePolicy, alpha: float, supported: np.ndarray) -> OnlinePolicy:
    """(1 - alpha) * first + alpha * second over the supported actions."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")

    def policy(observation, mask, recency, previous, step):
        p = (1.0 - alpha) * np.asarray(first(observation, mask, recency, previous, step), dtype=float)
        p = p + alpha * np.asarray(second(observation, mask, recency, previous, step), dtype=float)
        p[:, ~supported] = 0.0
        return p / p.sum(axis=1, keepdims=True)

    return policy
