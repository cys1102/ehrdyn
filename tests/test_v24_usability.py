import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np

import ehrdyn
from kdd2027_benchmark.full_direct_evaluator import (
    collect_repaired_dataset,
    evaluate_repaired_policy_batch,
)
from kdd2027_benchmark.full_ope import collect_observed_history_dataset
from kdd2027_benchmark.full_suite import ENVIRONMENT_SEEDS, PROFILES, dataset_seed, fixed_policy
from kdd2027_benchmark.offline_datasets import _minari_episodes, export_offline_datasets
from kdd2027_benchmark.public_controlled import controlled_environment


HAS_GYM = importlib.util.find_spec("gymnasium") is not None
HAS_MINARI = importlib.util.find_spec("minari") is not None
HAS_HDF5 = all(importlib.util.find_spec(dep) is not None for dep in ("h5py", "PIL"))
SEED = ENVIRONMENT_SEEDS[0]
MINARI_PROFILE = "aki"


@unittest.skipUnless(HAS_GYM, "Gymnasium extra is absent")
class GymTests(unittest.TestCase):
    def test_registration_and_public_seed_boundary(self):
        import gymnasium as gym

        for profile in PROFILES:
            with self.subTest(profile=profile):
                env = gym.make(f"ehrdyn/{profile}-v0")
                self.assertEqual(env.unwrapped.benchmark.seed, SEED)
                env.close()
                env = gym.make(f"ehrdyn/{profile}-v0", environment_seed=ENVIRONMENT_SEEDS[-1])
                self.assertEqual(env.unwrapped.benchmark.seed, ENVIRONMENT_SEEDS[-1])
                env.close()
        with self.assertRaisesRegex(ValueError, "public seeds"):
            gym.make("ehrdyn/sepsis-v0", environment_seed=0)

    def test_spaces_seed_and_unsupported_actions(self):
        import gymnasium as gym

        env = gym.make("ehrdyn/respiratory-v0")
        obs, info = env.reset(seed=0)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(set(obs), {"observations", "mask", "recency", "previous_action", "step"})
        untouched_mask = info["action_mask"].copy()
        info["action_mask"][:] = 0
        allowed = env.action_space.sample(mask=untouched_mask)
        rejected = int(np.flatnonzero(untouched_mask == 0)[0])
        with self.assertRaisesRegex(ValueError, "Unsupported action"):
            env.step(rejected)
        first = env.step(allowed)
        self.assertTrue(env.observation_space.contains(first[0]))
        self.assertEqual(first[0]["step"], 1)
        np.testing.assert_array_equal(first[4]["action_mask"], untouched_mask)
        env.reset(seed=0)
        second = env.step(allowed)
        for key in first[0]:
            np.testing.assert_array_equal(first[0][key], second[0][key])
        self.assertEqual(first[1:4], second[1:4])
        env.close()

    def test_exact_returns_against_repaired_batch_evaluator(self):
        import gymnasium as gym

        for profile in PROFILES:
            gym_env = gym.make(f"ehrdyn/{profile}-v0")
            env = gym_env.unwrapped.benchmark
            for name in ("minimum", "maximum", "supported_random", "behavior"):
                policy = fixed_policy(env, name)
                for seed in (0, 1, 2, 3):
                    with self.subTest(profile=profile, policy=name, seed=seed):
                        # A one-row batch has the identical exogenous stream layout.
                        policy_seed = 100 + seed
                        uniforms = np.random.default_rng(policy_seed).random(env.horizon)
                        with warnings.catch_warnings():
                            # The evaluator's standard error needs more than one row.
                            warnings.simplefilter("ignore", RuntimeWarning)
                            result = evaluate_repaired_policy_batch(env, policy, 1, seed, policy_seed)
                        obs, info = gym_env.reset(seed=seed)
                        discounted_return = 0.0
                        for step in range(env.horizon):
                            prob = policy(
                                obs["observations"][None], obs["mask"][None].astype(bool),
                                obs["recency"][None], np.asarray([obs["previous_action"]]), step,
                            )
                            action = int(env._draw(prob, uniforms[step:step + 1])[0])
                            self.assertTrue(info["action_mask"][action])
                            obs, reward, terminated, truncated, info = gym_env.step(action)
                            self.assertFalse(truncated)
                            discounted_return += (env.discount ** step) * reward
                            if terminated:
                                break
                        hazard = np.asarray((*env.contract.termination_hazards[:env.horizon - 1], 1.0))
                        expected_length = int(np.flatnonzero(env._streams(1, seed)["termination_u"][0] < hazard)[0]) + 1
                        self.assertTrue(terminated)
                        self.assertEqual(obs["step"], expected_length)
                        self.assertTrue(gym_env.observation_space.contains(obs))
                        self.assertFalse(obs["mask"].any())
                        self.assertEqual(discounted_return, result["returns"][0])
                        with self.assertRaises(gym.error.ResetNeeded):
                            gym_env.step(action)
            gym_env.close()

    def test_behavior_transitions_match_logged_generator(self):
        import gymnasium as gym

        for profile in ("sepsis", "respiratory"):
            gym_env = gym.make(f"ehrdyn/{profile}-v0")
            env = gym_env.unwrapped.benchmark
            data = collect_repaired_dataset(env, 1, 22, "ehr_matched")
            obs, _ = gym_env.reset(seed=22)
            for step in np.flatnonzero(data.valid[0]):
                np.testing.assert_array_equal(obs["observations"], data.observed[0, step])
                np.testing.assert_array_equal(obs["mask"], data.masks[0, step])
                np.testing.assert_array_equal(obs["recency"], data.deltas[0, step])
                obs, reward, terminated, truncated, _ = gym_env.step(int(data.actions[0, step]))
                self.assertEqual(np.float32(reward), data.rewards[0, step])
                self.assertEqual(terminated, data.done[0, step])
                self.assertFalse(truncated)
            gym_env.close()


class DatasetTests(unittest.TestCase):
    def test_npz_cli_matches_generator_roles(self):
        profile = "aki"
        profile_index = PROFILES.index(profile)
        seed = ENVIRONMENT_SEEDS[-1]
        env = controlled_environment(profile, seed)
        episodes = 3
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "export"
            command = [
                sys.executable, "-m", "kdd2027_benchmark.cli", "export-offline-datasets",
                "--output", str(output), "--profiles", profile, "--environment-seeds",
                str(seed), "--episodes", str(episodes),
            ]
            receipt = json.loads(subprocess.check_output(command, text=True))
            self.assertEqual((receipt["environment_count"], receipt["dataset_count"]), (1, 10))
            self.assertEqual(len(list(output.glob("*.npz"))), 10)
            train = ehrdyn.load_dataset(profile, seed, path=output)
            validation = ehrdyn.load_dataset(profile, seed, path=output, role="validation")
            ope = ehrdyn.load_dataset(profile, seed, path=output, role="ope", dataset_index=7)
            for actual, role, expected_seed in (
                (train, "train", 1_991_000_000 + profile_index * 1_000_000 + seed),
                (validation, "validation", 1_992_000_000 + profile_index * 1_000_000 + seed),
                (ope, "ope", dataset_seed(profile_index, ENVIRONMENT_SEEDS.index(seed), 7)),
            ):
                with self.subTest(role=role):
                    reference = collect_repaired_dataset(env, episodes, expected_seed, "ehr_matched")
                    logged = collect_observed_history_dataset(env, episodes, expected_seed, "ehr_matched")
                    pairs = {
                        "observations": reference.observed, "masks": reference.masks,
                        "recency": reference.deltas, "actions": reference.actions,
                        "next_observations": reference.next_observed,
                        "behavior_probabilities": reference.behavior_probability,
                        "rewards": reference.rewards, "terminal": reference.done, "valid": reference.valid,
                        "previous_actions": logged.previous_actions, "support": logged.support,
                        "discount": np.asarray(logged.discount),
                    }
                    self.assertEqual(set(actual), set(pairs) | {"metadata"})
                    for key, expected in pairs.items():
                        np.testing.assert_array_equal(actual[key], expected, strict=True)
                    metadata = actual["metadata"]
                    self.assertEqual(metadata["profile"], profile)
                    self.assertEqual(metadata["environment_seed"], seed)
                    self.assertEqual(metadata["dataset_seed"], expected_seed)
                    self.assertEqual(metadata["dataset_role"], role)
                    self.assertEqual(metadata["episode_count"], episodes)
                    self.assertEqual(metadata["package_version"], ehrdyn.__version__)
                    self.assertEqual(metadata["mechanism_sha256"], env.mechanism_hash)
                    self.assertTrue(metadata["generator"].endswith(".collect_repaired_dataset"))
            with self.assertRaises(FileExistsError):
                export_offline_datasets(output, profiles=(profile,), environment_seeds=(seed,), episodes=1)

    def test_rejects_nonpublic_seed_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "export"
            with self.assertRaisesRegex(ValueError, "public seeds"):
                export_offline_datasets(output, profiles=("aki",), environment_seeds=(0,), episodes=1)
            with self.assertRaisesRegex(ValueError, "public seeds"):
                ehrdyn.load_dataset("aki", 0, path=output)
            self.assertFalse(output.exists())

    def _check_episode(self, actual, arrays, index):
        length = int(arrays["valid"][index].sum())
        for key, array_key in (
            ("observations", "observations"), ("mask", "masks"),
            ("recency", "recency"), ("previous_action", "previous_actions"),
        ):
            np.testing.assert_array_equal(actual.observations[key][:-1], arrays[array_key][index, :length])
        np.testing.assert_array_equal(actual.observations["step"], np.arange(length + 1))
        for key in ("actions", "rewards", "terminations"):
            array_key = "terminal" if key == "terminations" else key
            np.testing.assert_array_equal(getattr(actual, key), arrays[array_key][index, :length])
        self.assertFalse(actual.truncations.any())
        self.assertFalse(actual.observations["mask"][-1].any())
        for key in ("next_observations", "behavior_probabilities"):
            np.testing.assert_array_equal(actual.infos[key][1:], arrays[key][index, :length])

    @unittest.skipUnless(HAS_MINARI, "Minari extra is absent")
    def test_minari_episode_buffers_match_valid_logs(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "export"
            export_offline_datasets(output, profiles=(MINARI_PROFILE,), environment_seeds=(SEED,), episodes=3)
            arrays = ehrdyn.load_dataset(MINARI_PROFILE, SEED, path=output)
            buffers = list(_minari_episodes(arrays))
            self.assertEqual(len(buffers), 3)
            for index, buffer in enumerate(buffers):
                self._check_episode(buffer, arrays, index)

    @unittest.skipUnless(HAS_MINARI and HAS_HDF5, "Minari HDF5 backend is absent")
    def test_native_minari_round_trip(self):
        with tempfile.TemporaryDirectory() as temporary:
            npz, minari = Path(temporary) / "npz", Path(temporary) / "minari"
            selection = {"profiles": (MINARI_PROFILE,), "environment_seeds": (SEED,), "episodes": 3}
            export_offline_datasets(npz, **selection)
            export_offline_datasets(minari, format="minari", **selection)
            arrays = ehrdyn.load_dataset(MINARI_PROFILE, SEED, path=npz)
            dataset = ehrdyn.load_dataset(MINARI_PROFILE, SEED, path=minari)
            self.assertEqual(dataset.total_episodes, 3)
            self.assertEqual(dataset.total_steps, arrays["valid"].sum())
            self.assertEqual(dataset.storage.metadata["ehrdyn"]["dataset_seed"], arrays["metadata"]["dataset_seed"])
            self.assertEqual(dataset.recover_environment().unwrapped.benchmark.seed, SEED)
            for index, episode in enumerate(dataset.iterate_episodes()):
                self._check_episode(episode, arrays, index)
