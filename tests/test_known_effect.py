from __future__ import annotations

import importlib.util
import unittest

import numpy as np

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("fitted extra is not installed")

import torch

from kdd2027_benchmark.fitted.kdd248_full_episode import (
    CalibratedRolloutProfile,
    LearnedSourceSimulator,
    ResponseRegime,
    TaskShape,
    build_unfitted_components,
)
from kdd2027_benchmark.fitted.known_effect import (
    STATE_UPDATE_WEIGHTS,
    KnownEffectSimulator,
    anti_oracle_policy,
    known_effect_simulator,
    mixture_policy,
    oracle_policy,
    stationary_action_marginal,
)
from kdd2027_benchmark.fitted.known_effect_diagnostics import (
    designed_policies,
    designed_policy_test,
    null_check,
    summarize_designed_policy_test,
)
from kdd2027_benchmark.fitted.run_kdd262_matched_fitted_simulator_ope import fixed_callback


class KnownEffectTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.task = TaskShape("fixture", 3, 4, 5)
        self.components = build_unfitted_components(self.task, "gaussian_recurrent", 3408, hidden_dim=8, latent_dim=8)
        self.profile = CalibratedRolloutProfile(
            state_mean=np.zeros(3), state_scale=np.ones(3), state_correlation_cholesky=np.eye(3),
            predicted_delta_center=np.zeros(3), predicted_delta_scale=np.ones(3), learned_signal_center=np.zeros(3),
            standardized_lower=np.full(3, -4.0), standardized_upper=np.full(3, 4.0),
            initial_action_probability=np.full(4, 0.25), action_transition_probability=np.full((4, 4), 0.25),
            initial_mask_probability=np.full(3, 0.8), mask_transition_probability=np.full((3, 2), 0.8),
            length_probability=np.full(5, 0.2),
        )
        self.supported = np.ones(4, dtype=bool)

    def simulator(self, gamma: float, mode: str = "terminal_once", delay: int = 0) -> KnownEffectSimulator:
        base = LearnedSourceSimulator(self.task, self.components, rollout_profile=self.profile, reward_emission_mode=mode)
        return known_effect_simulator(base, "sepsis", gamma=gamma, delay=delay, weights="upper")

    def test_null_effect_gives_identical_returns_for_every_policy(self) -> None:
        for mode in ("terminal_once", "per_step_head"):
            with self.subTest(mode=mode):
                sim = self.simulator(0.0, mode)
                policies = designed_policies(sim, self.supported)
                policies["minimum"] = fixed_callback(0, 4)
                policies["maximum"] = fixed_callback(3, 4)
                result = null_check(sim, policies, 256, 277001, 0.99)
                self.assertTrue(result["bit_identical"], result)

    def test_rewards_do_not_read_actions(self) -> None:
        sim = self.simulator(0.0, "per_step_head")
        first = sim.simulate(64, 277002, ResponseRegime.OBSERVED, forced_actions=np.zeros((64, 5), dtype=np.int64))
        with torch.no_grad():
            self.components.reward.head.weight[0, -4:] += torch.tensor([3.0, -1.0, 2.0, -4.0])
        second = sim.simulate(64, 277002, ResponseRegime.OBSERVED, forced_actions=np.full((64, 5), 3, dtype=np.int64))
        np.testing.assert_array_equal(first.observations, second.observations)
        # The reward head sees the action marginal, so a change to its action weights shifts every
        # reward by the same marginal-weighted constant, whatever action was taken.
        offset = second.rewards[first.valid_steps] - first.rewards[first.valid_steps]
        self.assertLess(float(np.ptp(offset)), 1e-5)

    def test_only_observed_regime(self) -> None:
        with self.assertRaises(RuntimeError):
            self.simulator(0.3).simulate(8, 1, ResponseRegime.NULL)

    def test_effect_orders_oracle_above_anti_oracle(self) -> None:
        sim = self.simulator(0.3)
        oracle, anti = oracle_policy(sim, self.supported), anti_oracle_policy(sim, self.supported)
        means = []
        for policy, offset in ((oracle, 11), (anti, 13)):
            batch = sim.simulate(4096, 277003, ResponseRegime.OBSERVED, policy=policy, policy_seed=277003 + offset)
            means.append(float(batch.discounted_returns(0.99).mean()))
        self.assertGreater(means[0], means[1])

    def test_gamma_limits_and_weights(self) -> None:
        with self.assertRaises(ValueError):
            self.simulator(0.5)  # 0.85^2 + 0.4^2 + 0.5^2 > 1
        self.assertEqual(STATE_UPDATE_WEIGHTS["upper"]["aki"], (0.85, 0.30))
        marginal = stationary_action_marginal(self.profile, 4)
        np.testing.assert_allclose(marginal, np.full(4, 0.25))

    def test_mixture_is_normalized_on_support(self) -> None:
        sim = self.simulator(0.3)
        supported = np.array([True, True, False, True])
        p = mixture_policy(oracle_policy(sim, supported), anti_oracle_policy(sim, supported), 0.5, supported)(
            np.zeros((5, 3), np.float32), np.ones((5, 3), bool), np.zeros((5, 3), np.float32), np.zeros(5, int), 0)
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        self.assertTrue((p[:, 2] == 0).all())

    def test_designed_policy_test_runs_and_summarizes(self) -> None:
        sim = self.simulator(0.3)
        truth, rows = designed_policy_test(
            sim, self.supported, discount=0.99, truth_episodes=256, truth_seeds=(1, 2), context_episodes=64,
            context_seed=3, cluster_count=4, cluster_seed=4, datasets=2, episodes_per_dataset=64,
            dataset_seed_base=5, denominators=("exact_behavior",))
        self.assertEqual(len(truth), 9)
        self.assertEqual(len(rows), 2 * 9 * 6)
        summary = summarize_designed_policy_test(truth, rows, bootstrap=20)
        self.assertEqual(len(summary), 6)
        self.assertTrue(all(np.isfinite(s["slope"]) for s in summary))


if __name__ == "__main__":
    unittest.main()


class ControlledHeadroomTests(unittest.TestCase):
    def test_released_headroom_table(self) -> None:
        from kdd2027_benchmark.controlled_headroom import dynamics_headroom, released_returns_path

        rows = {r["profile"]: r for r in dynamics_headroom(released_returns_path())}
        self.assertEqual(set(rows), {"aki", "heart_failure", "respiratory", "sepsis", "shock"})
        self.assertTrue(all(r["environments"] == 8 for r in rows.values()))
        self.assertAlmostEqual(rows["aki"]["true_model_minus_persistence"], 0.792, places=3)
        self.assertAlmostEqual(rows["heart_failure"]["true_model_minus_persistence"], 0.172, places=3)
        self.assertAlmostEqual(rows["sepsis"]["true_model_minus_persistence"], 0.170, places=3)
        self.assertLess(rows["aki"]["best_learned_minus_persistence"], rows["aki"]["true_model_minus_persistence"])
