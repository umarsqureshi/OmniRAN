"""Experiment configuration shared by the command-line entry points."""

from __future__ import annotations

import json
from pathlib import Path

EXPERIMENT_METHODS = {
    "leading_jet": ("omniran", "omnifold", "aussie"),
    "yukawa": ("omniran", "omnifold", "aussie"),
    "h1": ("omniran", "omnifold"),
}


def load_config(path: str | Path) -> dict:
    config = json.loads(Path(path).read_text())
    allowed = {"experiment", "methods", "seeds", "processed_dir", "output_root",
               "device", "num_workers", "num_threads"}
    if not isinstance(config, dict):
        raise ValueError("The experiment configuration must be an object")
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    experiment = config.get("experiment")
    if experiment not in EXPERIMENT_METHODS:
        raise ValueError(f"experiment must be one of {tuple(EXPERIMENT_METHODS)}")
    if not isinstance(config.get("methods"), dict) or not config["methods"]:
        raise ValueError("At least one method configuration is required")
    unknown = set(config["methods"]) - set(EXPERIMENT_METHODS[experiment])
    if unknown:
        raise ValueError(f"Unsupported methods for {experiment}: {sorted(unknown)}")
    for method, settings in config["methods"].items():
        if not isinstance(settings, dict):
            raise ValueError(f"methods.{method} must be an object")
        forbidden = {"seed", "seed_overrides", "experiment", "method", "output_dir", "processed_dir"} & set(settings)
        if forbidden:
            raise ValueError(f"methods.{method} cannot override {sorted(forbidden)}")
    seeds = config.get("seeds", [17, 23, 41, 59])
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("seeds must be a nonempty list of distinct nonnegative integers")
    config["seeds"] = seeds
    config.setdefault("processed_dir", f"data/{experiment}/processed")
    config.setdefault("output_root", "runs")
    config.setdefault("device", "auto")
    config.setdefault("num_workers", 0)
    config.setdefault("num_threads", 4)
    return config


def select_runs(config: dict, methods=None, seeds=None) -> tuple[list[str], list[int]]:
    methods = list(config["methods"]) if methods is None else list(methods)
    seeds = list(config["seeds"]) if seeds is None else list(seeds)
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Select distinct methods")
    if set(methods) - set(config["methods"]):
        raise ValueError("Selected methods must be present in the experiment configuration")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Select distinct nonnegative seeds")
    return methods, seeds


def training_config(config: dict, method: str, seed: int, *, resume=False) -> dict:
    result = {key: config[key] for key in (
        "experiment", "processed_dir", "device", "num_workers", "num_threads"
    )}
    result.update(config["methods"][method])
    result.update(method=method, seed=seed, resume=resume,
                  output_dir=str(Path(config["output_root"]) / config["experiment"] /
                                 method / f"seed_{seed}"))
    return result
