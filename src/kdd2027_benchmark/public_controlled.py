"""Resource and stream helpers for the public controlled environments."""
from functools import cache

import numpy as np

from .full_pomdp_v2 import KDD198EnvironmentV2
from .full_suite import ENVIRONMENT_SEEDS, PROFILES, deserialize_environment, load_manifest
from .resources import controlled_manifest_path


def public_indices(profile: str, environment_seed: int) -> tuple[int, int]:
    if profile not in PROFILES:
        raise ValueError(f"Unknown controlled profile {profile!r}. Choose from {PROFILES}.")
    if isinstance(environment_seed, (bool, np.bool_)) or not isinstance(
        environment_seed, (int, np.integer)
    ) or environment_seed not in ENVIRONMENT_SEEDS:
        raise ValueError(f"environment_seed must be one of the public seeds {ENVIRONMENT_SEEDS}.")
    return PROFILES.index(profile), ENVIRONMENT_SEEDS.index(environment_seed)


@cache
def _public_payloads() -> dict:
    manifest = load_manifest(controlled_manifest_path())
    return {
        (row["profile_contract"]["profile"], row["environment_seed"]): row
        for row in manifest["accepted_old_environments"]
    }


def controlled_environment(profile: str, environment_seed: int) -> KDD198EnvironmentV2:
    public_indices(profile, environment_seed)
    return deserialize_environment(_public_payloads()[profile, environment_seed])


def initial_previous_actions(env: KDD198EnvironmentV2, prior_u: np.ndarray) -> np.ndarray:
    marginal = np.asarray(env.contract.target_action_frequency, dtype=float)[env.supported]
    marginal /= marginal.sum()
    return env.supported[env._draw(np.broadcast_to(marginal, (len(prior_u), len(marginal))), prior_u)]
