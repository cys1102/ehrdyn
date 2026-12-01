"""Controlled-environment dynamics headroom (EHRDyn 2.3.0).

Within each controlled environment, returns are control-scaled (the worst of the four fixed
controls is 0 and the best is 1). The headroom of a profile is the history-only true-model
planner's control-scaled return minus the persistence planner's, both using the same
four-step planner and observed history only. The learned gap is the best learned
transition-model planner minus persistence. A profile with large headroom and a small
learned gap rewards better dynamics models that the evaluated models do not supply.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

from .resources import installed_resource_path

CONTROLS = ("behavior", "supported_random", "minimum", "maximum")
TRUE_MODEL = "history_only_true_model_planner"
PERSISTENCE = "persistence_locf_plus_h4_support_only"
SUFFIX = "_plus_h4_support_only"


def dynamics_headroom(path: Path) -> list[dict[str, Any]]:
    returns: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            returns[(row["profile"], row["environment_seed"])][row["method"]] = float(row["mean_return"])
    scaled_by_profile: dict[str, list[dict[str, float]]] = defaultdict(list)
    for (profile, _), values in returns.items():
        low = min(values[c] for c in CONTROLS)
        width = max(values[c] for c in CONTROLS) - low
        if width <= 0:
            raise ValueError("degenerate control range")
        scaled_by_profile[profile].append({m: (v - low) / width for m, v in values.items()})
    rows = []
    for profile, envs in sorted(scaled_by_profile.items()):
        def mean(method: str) -> float:
            return sum(env[method] for env in envs) / len(envs)

        learned = sorted({m for env in envs for m in env if m.endswith(SUFFIX) and m != PERSISTENCE})
        best = max(learned, key=mean)
        rows.append({
            "profile": profile,
            "environments": len(envs),
            "true_model_minus_persistence": mean(TRUE_MODEL) - mean(PERSISTENCE),
            "best_learned_model": best.removesuffix(SUFFIX),
            "best_learned_minus_persistence": mean(best) - mean(PERSISTENCE),
        })
    return rows


def released_returns_path() -> Path:
    """Aggregate per-environment planner returns for the 40 public development environments."""
    return installed_resource_path("release", "v2.3.0", "controlled_planner_returns.csv")
