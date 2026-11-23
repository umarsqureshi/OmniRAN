"""The fixed observable selection and bin edges used in the manuscript."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


METHODS = ("omnifold", "omniran", "aussie")
METHOD_LABELS = dict(omnifold="OmniFold", omniran="OmniRAN", aussie="Aussie")


def paper_spec(experiment):
    if experiment not in ("leading_jet", "yukawa", "h1"):
        raise ValueError(f"Unknown experiment: {experiment}")
    path = Path(__file__).with_name("report_assets") / f"{experiment}.json"
    return json.loads(path.read_text())


def observable_values(dataset, experiment):
    indices = np.asarray(dataset.indices, dtype=np.int64)
    names = [item["name"] for item in paper_spec(experiment)["observables"]]
    required = [name for name in names if name != "ln_rho"]
    values = {name: np.array(dataset.observables[name][indices], dtype=np.float64) for name in required}
    if experiment == "leading_jet":
        for name in ("jet_mass", "softdrop_mass"):
            near_zero = (values[name] < 0) & (values[name] >= -1e-3)
            values[name][near_zero] = 0.
        mass, pt = values["softdrop_mass"], values["jet_pt"]
        rho = np.full(len(indices), np.nan)
        valid = np.isfinite(mass) & np.isfinite(pt) & (pt > 0)
        rho[valid & (mass <= 0)] = -np.inf
        positive = valid & (mass > 0)
        rho[positive] = 2 * (np.log(mass[positive]) - np.log(pt[positive]))
        values["ln_rho"] = rho
    return {name: values[name] for name in names}


def figure_groups(experiment, spec=None):
    spec = paper_spec(experiment) if spec is None else spec
    names = [item["name"] for item in spec["observables"]]
    groups = []
    for level in spec["bin_edges"]:
        for start in range(0, len(names), 6):
            if experiment == "leading_jet" and start == 12:
                continue
            groups.append((f"{experiment}_{level}_{start // 6 + 1}",
                           [(level, name) for name in names[start:start + 6]]))
    if experiment == "leading_jet":
        groups.append(("leading_jet_composition",
                       [(level, name) for level in ("truth", "reco") for name in names[12:]]))
    return groups
