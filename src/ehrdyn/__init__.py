"""Gymnasium registration and offline dataset loading for public EHRDyn."""
from importlib.util import find_spec

from kdd2027_benchmark import PACKAGE_VERSION as __version__
from kdd2027_benchmark.offline_datasets import load_dataset

__all__ = ["__version__", "load_dataset"]

if find_spec("gymnasium") is not None:
    from kdd2027_benchmark.gym_env import register_environments

    register_environments()
