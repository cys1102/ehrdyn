"""Diagnostics for the known-effect fitted simulators (EHRDyn 2.3.0).

* ``null_check``: at gamma = 0 every policy must return identical episodes under common
  random numbers, because actions have no pathway to returns.
* ``designed_policy_test``: OPE on target policies whose departure from logged behavior and
  whose true value are set by construction. Behavior B is mixed toward the known-effect
  oracle (value rises) or the anti-oracle (value falls). Truth comes from direct rollouts;
  estimates come from fresh logged datasets under each requested OPE denominator.
* ``summarize_designed_policy_test``: per task and estimator, the least-squares slope of
  the mean signed error on the true value difference from B, a dataset-bootstrap interval,
  and the errors at the two extreme mixtures.

Aggregate rows only. Truth and estimates are simulator quantities, not clinical values.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import numpy as np

from .kdd202b_policy_ope import point_policy_groups, target_probabilities
from .kdd248_full_episode import ResponseRegime
from .known_effect import KnownEffectSimulator, anti_oracle_policy, mixture_policy, oracle_policy
from .run_kdd262_matched_fitted_simulator_ope import (
    behavior_callback,
    fit_context_encoder,
    logged_data_from_batch,
    probability_safe,
)

ALPHAS = (0.25, 0.5, 0.75, 1.0)
DENOMINATORS = ("crossfit_stronger", "exact_behavior")


def designed_policies(simulator: KnownEffectSimulator, supported: np.ndarray) -> dict[str, Any]:
    behavior = behavior_callback(simulator.rollout_profile, simulator.task)
    oracle = oracle_policy(simulator, supported)
    anti = anti_oracle_policy(simulator, supported)
    policies: dict[str, Any] = {"B": behavior}
    for alpha in ALPHAS:
        policies[f"Mplus_{alpha:g}"] = mixture_policy(behavior, oracle, alpha, supported)
    for alpha in ALPHAS:
        policies[f"Mminus_{alpha:g}"] = mixture_policy(behavior, anti, alpha, supported)
    return {name: probability_safe(policy) for name, policy in policies.items()}


def _returns(simulator, policy, episodes: int, seed: int, policy_seed: int, discount: float) -> np.ndarray:
    batch = simulator.simulate(episodes, seed, ResponseRegime.OBSERVED, policy=policy, policy_seed=policy_seed)
    return batch.discounted_returns(discount)


def null_check(simulator: KnownEffectSimulator, policies: Mapping[str, Any], episodes: int, seed: int,
               discount: float, policy_seed_stride: int = 1009) -> dict[str, Any]:
    if simulator.gamma != 0.0:
        raise ValueError("the null check requires gamma = 0")
    returns = {name: _returns(simulator, p, episodes, seed, seed + (i + 1) * policy_seed_stride, discount)
               for i, (name, p) in enumerate(policies.items())}
    reference = next(iter(returns.values()))
    worst = max(float(np.max(np.abs(r - reference))) for r in returns.values())
    return {"policies": len(returns), "episodes": episodes, "max_abs_episode_difference": worst,
            "bit_identical": all(np.array_equal(r, reference) for r in returns.values())}


def designed_policy_test(
    simulator: KnownEffectSimulator,
    supported: np.ndarray,
    *,
    discount: float,
    truth_episodes: int,
    truth_seeds: Iterable[int],
    context_episodes: int,
    context_seed: int,
    cluster_count: int,
    cluster_seed: int,
    datasets: int,
    episodes_per_dataset: int,
    dataset_seed_base: int,
    crossfit_folds: int = 5,
    denominator_pseudocount: float = 0.5,
    nuisance_pseudocount: float = 0.5,
    denominators: Iterable[str] = DENOMINATORS,
    policy_seed_stride: int = 1009,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    policies = designed_policies(simulator, supported)
    truth_seeds = list(truth_seeds)
    returns = {}
    for index, (name, policy) in enumerate(policies.items()):
        parts = [_returns(simulator, policy, truth_episodes, s, s + (200 + index) * policy_seed_stride, discount)
                 for s in truth_seeds]
        returns[name] = np.concatenate(parts)
    truth = []
    for name, value in returns.items():
        paired = value - returns["B"]
        truth.append({"policy": name, "value": float(value.mean()), "se": float(value.std(ddof=1) / math.sqrt(len(value))),
                      "minus_behavior": float(paired.mean()),
                      "minus_behavior_se": float(paired.std(ddof=1) / math.sqrt(len(paired)))})
    context = simulator.simulate(context_episodes, context_seed, ResponseRegime.OBSERVED)
    encoder = fit_context_encoder(context, cluster_count, cluster_seed)
    rows = []
    for d in range(datasets):
        seed = dataset_seed_base + d
        data = logged_data_from_batch(simulator.simulate(episodes_per_dataset, seed, ResponseRegime.OBSERVED),
                                      encoder, supported, discount)
        groups = {name: [target_probabilities(data, policy)] for name, policy in policies.items()}
        for denominator in denominators:
            point, diagnostics = point_policy_groups(data, groups, denominator, None, crossfit_folds,
                                                     denominator_pseudocount, nuisance_pseudocount, seed)
            for name, estimates in point.items():
                for estimator, estimate in estimates.items():
                    rows.append({"denominator": denominator, "dataset_index": d, "policy": name,
                                 "estimator": estimator, "estimate": float(estimate),
                                 "ess": float(diagnostics[name]["ess"])})
    return truth, rows


def summarize_designed_policy_test(truth: list[dict[str, Any]], rows: list[dict[str, Any]],
                                   bootstrap: int = 2000, seed: int = 2777001) -> list[dict[str, Any]]:
    value = {t["policy"]: t["value"] for t in truth}
    delta = {t["policy"]: t["minus_behavior"] for t in truth}
    scale = abs(value["Mplus_1"] - value["Mminus_1"])
    names = [n for n in value if n != "B"]
    rng = np.random.default_rng(seed)
    out = []
    keys = sorted({(r["denominator"], r["estimator"]) for r in rows})
    for denominator, estimator in keys:
        local = [r for r in rows if r["denominator"] == denominator and r["estimator"] == estimator]
        datasets = sorted({r["dataset_index"] for r in local})
        err = np.array([[next(r["estimate"] for r in local if r["dataset_index"] == d and r["policy"] == n) - value[n]
                         for n in names] for d in datasets]) / scale
        x = np.array([delta[n] for n in names]) / scale
        xc = x - x.mean()

        def slope(e: np.ndarray) -> float:
            y = e.mean(axis=0)
            return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())

        boots = [slope(err[rng.integers(0, len(err), len(err))]) for _ in range(bootstrap)]
        lo, hi = np.quantile(boots, [0.025, 0.975])
        mean_err = err.mean(axis=0)
        out.append({"denominator": denominator, "estimator": estimator, "slope": slope(err),
                    "slope_ci_low": float(lo), "slope_ci_high": float(hi),
                    "error_full_oracle_mixture": float(mean_err[names.index("Mplus_1")]),
                    "error_full_anti_oracle_mixture": float(mean_err[names.index("Mminus_1")]),
                    "designed_value_range": scale})
    return out
