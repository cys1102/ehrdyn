"""Export public controlled logs with their frozen train, validation, and OPE roles."""
from __future__ import annotations

import json
from collections.abc import Iterable
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import PACKAGE_VERSION
from .full_direct_evaluator import collect_repaired_dataset
from .full_suite import (
    DATASETS_PER_ENVIRONMENT,
    ENVIRONMENT_SEEDS,
    EPISODES_PER_DATASET,
    PROFILES,
    dataset_seed,
)
from .public_controlled import controlled_environment, initial_previous_actions, public_indices


def _dataset_name(profile: str, seed: int, role: str, index: int) -> str:
    public_indices(profile, seed)
    if role == "ope" and 0 <= index < DATASETS_PER_ENVIRONMENT:
        role = f"ope-{index}"
    elif role not in ("train", "validation") or index != 0:
        raise ValueError("Use train, validation, or ope with dataset_index in 0..7 for OPE.")
    return f"ehrdyn-{profile}-{seed}-{role}-v0"


def _role_settings(profile_index: int, environment_index: int, environment_seed: int):
    # KDD267 _build_groups uses these installed settings for all trainable methods.
    config = Path(__file__).parent / "fitted/configs/kdd267_21_method_successor_v1.json"
    controlled = json.loads(config.read_text(encoding="utf-8"))["controlled"]
    stride = profile_index * controlled["profile_seed_stride"]
    for role in ("train", "validation"):
        yield (
            role, 0, controlled[f"{role}_seed_base"] + stride + environment_seed,
            controlled[f"{role}_episodes"], controlled["behavior_family"],
        )
    # full_suite._run_environment_ope uses these independent logged replicates.
    for index in range(DATASETS_PER_ENVIRONMENT):
        yield (
            "ope", index, dataset_seed(profile_index, environment_index, index),
            EPISODES_PER_DATASET, "ehr_matched",
        )


def _public_arrays(env, data, seed: int) -> dict[str, np.ndarray]:
    previous = np.empty_like(data.actions)
    previous[:, 0] = initial_previous_actions(env, env._streams(len(previous), seed)["prior_u"])
    previous[:, 1:] = data.actions[:, :-1]
    support = np.zeros(env.contract.action_count, dtype=bool)
    support[env.supported] = True
    return {
        "observations": data.observed,
        "masks": data.masks,
        "recency": data.deltas,
        "actions": data.actions,
        "next_observations": data.next_observed,
        "behavior_probabilities": data.behavior_probability,
        "rewards": data.rewards,
        "terminal": data.done,
        "valid": data.valid,
        "previous_actions": previous,
        "support": support,
        "discount": np.asarray(env.discount),
    }


def _require_minari() -> None:
    if find_spec("minari") is None:
        raise ImportError("Minari format requires ehrdyn-icu[datasets].")
    if find_spec("h5py") is None or find_spec("PIL") is None:
        raise ImportError("Minari HDF5 storage requires ehrdyn-icu[datasets], which installs h5py and Pillow.")


def _minari_episodes(arrays):
    from minari.data_collector import EpisodeBuffer

    for index, valid in enumerate(arrays["valid"]):
        length = int(valid.sum())
        observations = arrays["observations"][index, :length]
        masks = arrays["masks"][index, :length]
        recency = arrays["recency"][index, :length]
        actions = arrays["actions"][index, :length]
        previous = arrays["previous_actions"][index, :length]
        probabilities = arrays["behavior_probabilities"][index, :length]
        next_observations = arrays["next_observations"][index, :length]
        yield EpisodeBuffer(
            observations={
                "observations": np.concatenate((observations, np.zeros_like(observations[:1]))),
                "mask": np.concatenate((masks, np.zeros_like(masks[:1]))).astype(np.int8),
                "recency": np.concatenate((recency, recency[-1:] + 1.0)),
                "previous_action": np.concatenate((previous, actions[-1:])),
                "step": np.arange(length + 1),
            },
            actions=actions,
            rewards=arrays["rewards"][index, :length],
            terminations=arrays["terminal"][index, :length],
            truncations=np.zeros(length, dtype=bool),
            infos={
                "action_mask": np.broadcast_to(arrays["support"], (length + 1, len(arrays["support"]))),
                "behavior_probabilities": np.concatenate((np.zeros_like(probabilities[:1]), probabilities)),
                "next_observations": np.concatenate((np.zeros_like(next_observations[:1]), next_observations)),
            },
        )


def _write_minari(destination, gym_env, arrays, metadata) -> None:
    from minari import __version__ as minari_version
    from minari.dataset.minari_storage import MinariStorage

    destination.mkdir()
    storage = MinariStorage.new(
        destination / "data", gym_env.observation_space, gym_env.action_space,
        env_spec=gym_env.spec,
    )
    storage.update_metadata({
        "dataset_id": destination.name,
        "minari_version": minari_version,
        "algorithm_name": metadata["behavior_family"],
        "description": "EHRDyn public controlled logs",
        "ehrdyn": {
            **metadata,
            "discount": float(arrays["discount"]),
            "support": arrays["support"].tolist(),
        },
    })
    storage.update_episodes(_minari_episodes(arrays))


def export_offline_datasets(
    output: str | Path, *, format: str = "npz", profiles: Iterable[str] = PROFILES,
    environment_seeds: Iterable[int] = ENVIRONMENT_SEEDS, episodes: int | None = None,
) -> dict:
    """Export logs to a new or empty directory. An episode limit caps each split."""
    if format not in ("npz", "minari"):
        raise ValueError("format must be npz or minari.")
    if episodes is not None and episodes <= 0:
        raise ValueError("episodes must be positive.")
    selections = [
        (profile, seed, *public_indices(profile, seed))
        for profile in dict.fromkeys(profiles)
        for seed in dict.fromkeys(environment_seeds)
    ]
    if not selections:
        raise ValueError("Select at least one public environment.")

    if format == "minari":
        _require_minari()
        import gymnasium as gym
        import ehrdyn  # registers the recoverable Gymnasium environment IDs

    output = Path(output).absolute()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Output must be a new or empty directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    # Publish only after every selected dataset has been written.
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "export"
        stage.mkdir()
        for profile, seed, profile_index, environment_index in selections:
            env = controlled_environment(profile, seed)
            gym_env = gym.make(f"ehrdyn/{profile}-v0", environment_seed=int(seed)) if format == "minari" else None
            for role, index, stream_seed, count, family in _role_settings(profile_index, environment_index, seed):
                count = min(count, episodes) if episodes is not None else count
                data = collect_repaired_dataset(env, count, stream_seed, family)
                arrays = _public_arrays(env, data, stream_seed)
                metadata = {
                    "profile": profile,
                    "environment_seed": int(seed),
                    "dataset_seed": int(stream_seed),
                    "dataset_role": role,
                    "dataset_index": index if role == "ope" else None,
                    "episode_count": count,
                    "package_version": PACKAGE_VERSION,
                    "generator": "kdd2027_benchmark.full_direct_evaluator.collect_repaired_dataset",
                    "mechanism_sha256": env.mechanism_hash,
                    "behavior_family": family,
                }
                destination = stage / _dataset_name(profile, seed, role, index)
                if gym_env is not None:
                    _write_minari(destination, gym_env, arrays, metadata)
                else:
                    np.savez_compressed(destination.with_suffix(".npz"), **arrays, metadata=json.dumps(metadata))
                rows.append(metadata)
            if gym_env is not None:
                gym_env.close()
        stage.rename(output)
    return {"format": format, "environment_count": len(selections), "dataset_count": len(rows), "datasets": rows}


def load_dataset(
    profile: str, environment_seed: int, *, path: str | Path = "offline-datasets",
    role: str = "train", dataset_index: int = 0, format: str | None = None,
):
    """Load a local NPZ dictionary or a MinariDataset. The default role is train."""
    if format not in (None, "npz", "minari"):
        raise ValueError("format must be npz or minari.")
    base = Path(path) / _dataset_name(profile, environment_seed, role, dataset_index)
    npz_path = base.with_suffix(".npz")
    minari_path = base / "data"
    if format is None and npz_path.is_file() and minari_path.is_dir():
        raise ValueError("Both dataset formats exist. Pass format to select one.")
    if format == "npz" or (format is None and npz_path.is_file()):
        with np.load(npz_path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files if key != "metadata"}
            return {**arrays, "metadata": json.loads(archive["metadata"].item())}
    if minari_path.is_dir():
        _require_minari()
        from minari import MinariDataset

        return MinariDataset(minari_path)
    raise FileNotFoundError(f"No exported dataset found at {base}.")
