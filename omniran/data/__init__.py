"""Dataset preparation and a common paired-event interface."""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
import json

import numpy as np

_ALIASES = {"leading_jet": "leading_jet", "zjets": "leading_jet",
            "yukawa": "yukawa", "h1": "h1"}


def get_backend(experiment: str):
    try:
        name = _ALIASES[experiment]
    except KeyError as error:
        raise ValueError(f"Unknown experiment {experiment!r}; choose leading_jet, yukawa, or h1") from error
    return import_module(f"{__name__}.{name}")


def prepare(experiment: str, raw_dir: str | Path, processed_dir: str | Path,
            *, reuse_existing: bool = False, **options) -> dict:
    """Prepare both samples with the paper's fixed, paired 75/10/15 split."""
    backend = get_backend(experiment)
    options = {"seed": 12345, "train_fraction": .75, "val_fraction": .10,
               "max_events": None, **options}
    destination = Path(processed_dir)
    for sample in backend.SAMPLES:
        path = destination / sample
        if path.exists() and reuse_existing:
            manifest = json.loads((path / "manifest.json").read_text())
            for key in ("seed", "train_fraction", "val_fraction"):
                if manifest.get(key) != options[key]:
                    raise ValueError(f"Existing {sample} cache has different {key}")
            if options["max_events"] not in (None, -1):
                if manifest.get("max_events") != options["max_events"]:
                    raise ValueError(f"Existing {sample} cache has a different event limit")
            elif manifest.get("full_dataset") is False:
                raise ValueError(f"Existing {sample} cache contains a capped sample")
            if experiment == "yukawa" and sample == "target":
                if manifest.get("data_angle_degrees") != options.get("data_angle", 45.):
                    raise ValueError("Existing target cache has a different CP angle")
            if experiment == "h1" and manifest.get("periods") != list(options.get("periods", backend.DEFAULT_PERIODS)):
                raise ValueError("Existing H1 cache uses different run periods")
            continue
        backend.prepare_dataset(raw_dir, destination, sample, **options)
    return backend.validate_cache(destination, production=False)


_PAPER_EVENT_COUNTS = {
    "leading_jet": {"Pythia26": 1_632_442, "Herwig": 1_686_956},
    "yukawa": {"source": 6_823_108, "target": 442_506},
    "h1": {"source": 4_278_288, "target": 3_988_694},
}


def validate_paper_cache(experiment: str, cache_dir: str | Path) -> dict:
    """Require the complete paper samples and their exact shared row split."""
    backend = get_backend(experiment)
    experiment = _ALIASES[experiment]
    manifests = backend.validate_cache(cache_dir, production=True)
    for sample, manifest in manifests.items():
        for key, expected in (("seed", 12345), ("train_fraction", .75), ("val_fraction", .10)):
            if manifest.get(key) != expected:
                raise ValueError(f"Paper cache requires {key}={expected}; {sample} has {manifest.get(key)!r}")
        n = _PAPER_EVENT_COUNTS[experiment][sample]
        if manifest.get("n_events") != n:
            raise ValueError(f"Paper cache requires all {n:,} {sample} events; found {manifest.get('n_events')!r}")
        if manifest.get("full_dataset") is False or manifest.get("max_events") not in (None, -1):
            raise ValueError(f"Paper cache cannot use a capped {sample} sample")
        if experiment == "leading_jet":
            shards = [{"name": f"{sample}_Zjet_pTZ-200GeV_{i}.npz",
                       "rows_used": min(100_000, n - i * 100_000)} for i in range(17)]
            if manifest.get("source_files") != shards:
                raise ValueError(f"Paper cache requires all 17 complete {sample} shards in their original order")
        elif experiment == "yukawa":
            if manifest.get("max_reco_objects") != 8:
                raise ValueError("Paper Yukawa cache requires the first eight reconstructed object slots")
            if sample == "source" and manifest.get("source_angle_selection") != "all":
                raise ValueError("Paper Yukawa source must retain all CP angles")
            if sample == "target" and manifest.get("data_angle_degrees") != 45.:
                raise ValueError("Paper Yukawa target must select CP angle 45 degrees")
        elif manifest.get("periods") != ["Eminus06"] or manifest.get("selection") != "pass_reco == 1 and pass_gen == 1":
            raise ValueError("Paper H1 cache requires matched Eminus06 events")

        root = Path(cache_dir) / sample
        if experiment == "leading_jet":
            with np.load(root / "metadata.npz", allow_pickle=False) as metadata:
                actual = metadata["split"]
        else:
            actual = np.load(root / "split.npy", mmap_mode="r", allow_pickle=False)
        order = np.random.default_rng(12345 + sum(sample.encode("ascii"))).permutation(n)
        a, b = round(.75 * n), round(.10 * n)
        if (not np.all(actual[order[:a]] == 0) or not np.all(actual[order[a:a + b]] == 1)
                or not np.all(actual[order[a + b:]] == 2)):
            raise ValueError(f"{sample} row split differs from the paper's deterministic split")
    return manifests


__all__ = ["get_backend", "prepare", "validate_paper_cache"]
