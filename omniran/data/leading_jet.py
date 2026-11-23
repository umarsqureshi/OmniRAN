"""Paired full-constituent leading jets from the OmniFold Z+jets sample.

Zenodo 3548091 stores each row's matched generator (``gen``) and Delphes
(``sim``) leading jets.  The original particle columns are
``(pT/100, y-y_jet, phi-phi_jet, PID/10)``.  Cached particles are full ragged
sets sorted by descending pT and converted to
``(pT GeV, delta_y, wrapped delta_phi, integer PID code 0..13)``.
PID code zero is a real photon: only pT=0 denotes padding.

The same split applies to both levels of a generator.  Herwig generator-level
jets are access-gated by default because they are target truth for *blind*
evaluation, never a source of training or checkpoint selection data.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

SAMPLES = ("Pythia26", "Herwig")
SAMPLE_ALIASES = {"source": "Pythia26", "target": "Herwig"}
SPLITS = {"train": 0, "val": 1, "test": 2}
LEVELS = ("gen", "sim")
OBSERVABLE_NAMES = (
    "jet_pt", "jet_y", "jet_mass", "multiplicity", "lha", "width",
    "angularity2", "tau2", "tau21", "softdrop_mass", "zg",
    "photon_pt_fraction", "charged_pt_fraction", "pt_dispersion",
)
# EnergyFlow PID codes are 0:photon, 1/2:charged pions, 3:K0_L,
# 4/5:e+/e-, 6/7:mu+/mu-, 8/9:charged kaons, 10/11:p/pbar,
# 12/13:neutron/antineutron. Charge conjugate order is immaterial here.
CHARGED_PID_CODES = np.array((1, 2, 4, 5, 6, 7, 8, 9, 10, 11), dtype=np.int8)


def _source_files(raw_dir: Path, sample: str) -> list[Path]:
    if sample not in SAMPLES:
        raise ValueError(f"Unknown sample {sample}; choose from {SAMPLES}")
    regex = re.compile(rf"^{re.escape(sample)}_Zjet_pTZ-200GeV_(\d+)\.npz$")
    files = [(int(match.group(1)), path) for path in raw_dir.iterdir()
             if (match := regex.match(path.name))]
    files.sort()
    if not files:
        raise FileNotFoundError(f"No {sample} shards in {raw_dir}; run download.py first")
    return [path for _, path in files]


def _selected_shards(files: list[Path], max_events: Optional[int]) -> list[tuple[Path, int]]:
    selected = []
    remaining = max_events
    for path in files:
        with np.load(path, allow_pickle=False) as source:
            n = int(source["sim_jets"].shape[0])
            if source["gen_jets"].shape[0] != n:
                raise ValueError(f"Unpaired gen/sim rows in {path}")
        take = n if remaining is None else min(n, remaining)
        if take:
            selected.append((path, take))
        if remaining is not None:
            remaining -= take
            if remaining <= 0:
                break
    return selected


def _count_particles(selected: list[tuple[Path, int]], level: str) -> np.ndarray:
    counts = []
    for path, take in selected:
        with np.load(path, allow_pickle=False) as source:
            particles = source[f"{level}_particles"][:take]
            if particles.ndim != 3 or particles.shape[2] != 4:
                raise ValueError(f"Expected padded (N,P,4) particles in {path}")
            if np.any(particles[:, :, 0] < 0):
                raise ValueError(f"Negative particle pT in {path}")
            counts.append(np.count_nonzero(particles[:, :, 0] > 0, axis=1).astype(np.int32))
    return np.concatenate(counts)


def _write_level(selected: list[tuple[Path, int]], level: str, output_dir: Path,
                 offsets: np.ndarray) -> dict[str, np.ndarray]:
    total = int(offsets[-1])
    particles_path = output_dir / f"{level}_particles.npy"
    packed = np.lib.format.open_memmap(particles_path, mode="w+", dtype=np.float32, shape=(total, 4))
    np.save(output_dir / f"{level}_offsets.npy", offsets)
    n_events = len(offsets) - 1
    jets = np.empty((n_events, 4), dtype=np.float32)
    obs = {name: np.empty(n_events, dtype=np.float32) for name in OBSERVABLE_NAMES}
    cursor = 0
    for path, take in selected:
        with np.load(path, allow_pickle=False) as source:
            source_jets = np.asarray(source[f"{level}_jets"][:take], dtype=np.float32)
            if source_jets.shape != (take, 4) or not np.all(np.isfinite(source_jets)):
                raise ValueError(f"Invalid {level}_jets in {path}")
            jets[cursor:cursor + take] = source_jets
            source_counts = source[f"{level}_mults"][:take]
            counted = np.diff(offsets[cursor:cursor + take + 1])
            if not np.array_equal(source_counts, counted):
                raise ValueError(f"{level} multiplicity differs from pT>0 mask in {path}")
            official = {
                "lha": "lhas", "width": "widths", "angularity2": "ang2s",
                "tau2": "tau2s", "softdrop_mass": "sdms", "zg": "zgs",
            }
            for name, suffix in official.items():
                obs[name][cursor:cursor + take] = source[f"{level}_{suffix}"][:take]
            obs["jet_pt"][cursor:cursor + take] = source_jets[:, 0]
            obs["jet_y"][cursor:cursor + take] = source_jets[:, 1]
            obs["jet_mass"][cursor:cursor + take] = source_jets[:, 3]
            obs["multiplicity"][cursor:cursor + take] = counted
            width = obs["width"][cursor:cursor + take]
            tau2 = obs["tau2"][cursor:cursor + take]
            obs["tau21"][cursor:cursor + take] = np.divide(
                tau2, width, out=np.zeros(take, dtype=np.float32), where=width > 0)
            source_particles = source[f"{level}_particles"][:take]
            # Sort and pack bounded chunks to avoid millions of per-jet Python
            # operations while keeping peak memory modest for the full sample.
            for first in range(0, take, 4096):
                last = min(first + 4096, take)
                rows = source_particles[first:last]
                order = np.argsort(-rows[:, :, 0], axis=1, kind="stable")
                sorted_rows = np.take_along_axis(rows, np.broadcast_to(order[:, :, None], rows.shape), axis=1)
                positive = sorted_rows[:, :, 0] > 0
                counts = np.count_nonzero(positive, axis=1)
                expected = np.diff(offsets[cursor + first:cursor + last + 1])
                if not np.array_equal(counts, expected) or np.any(counts == 0):
                    raise ValueError(f"Particle count changed or empty jet in {path}")
                valid = sorted_rows[positive]
                if not np.all(np.isfinite(valid)):
                    raise ValueError(f"Nonfinite particle in {path}, rows {first}:{last}")
                pid_code = np.rint(valid[:, 3] * 10).astype(np.int8)
                if np.any((pid_code < 0) | (pid_code > 13)) or np.any(
                    np.abs(valid[:, 3] * 10 - pid_code) > 0.01
                ):
                    raise ValueError(f"Unknown PID code in {path}, rows {first}:{last}")
                begin, end = int(offsets[cursor + first]), int(offsets[cursor + last])
                packed[begin:end, 0] = valid[:, 0] * 100.0
                packed[begin:end, 1] = valid[:, 1]
                packed[begin:end, 2] = (valid[:, 2] + np.pi) % (2 * np.pi) - np.pi
                packed[begin:end, 3] = pid_code
                local_starts = offsets[cursor + first:cursor + last] - begin
                pts = valid[:, 0]
                total_pt = np.add.reduceat(pts, local_starts)
                photon_pt = np.add.reduceat(np.where(pid_code == 0, pts, 0.0), local_starts)
                charged_pt = np.add.reduceat(np.where(np.isin(pid_code, CHARGED_PID_CODES), pts, 0.0), local_starts)
                squared_pt = np.add.reduceat(np.square(pts), local_starts)
                destination_slice = slice(cursor + first, cursor + last)
                obs["photon_pt_fraction"][destination_slice] = photon_pt / total_pt
                obs["charged_pt_fraction"][destination_slice] = charged_pt / total_pt
                obs["pt_dispersion"][destination_slice] = np.sqrt(squared_pt) / total_pt
            cursor += take
            print(f"packed {level} {path.name}: {cursor}/{n_events} jets", flush=True)
            del source_particles
    if cursor != n_events:
        raise RuntimeError(f"Packed {cursor} rows, expected {n_events}")
    packed.flush()
    del packed
    if not np.all(jets[:, 0] > 0):
        raise ValueError(f"Nonpositive jet pT found at {level} level")
    return {f"{level}_jets": jets, **{f"{level}_obs_{name}": value for name, value in obs.items()}}


def prepare_dataset(raw_dir: str | Path, cache_dir: str | Path, sample: str,
                    max_events: Optional[int] = None, seed: int = 12345,
                    train_fraction: float = .75, val_fraction: float = .10) -> Path:
    """Build compact memmapped ragged gen/sim arrays with paired deterministic splits."""
    sample = SAMPLE_ALIASES.get(sample, sample)
    if max_events is not None and max_events <= 0:
        if max_events == -1:
            max_events = None
        else:
            raise ValueError("max_events must be positive, None, or -1")
    if train_fraction <= 0 or val_fraction <= 0 or train_fraction + val_fraction >= 1:
        raise ValueError("Fractions must leave nonempty train, val, and test splits")
    raw_dir, cache_dir = Path(raw_dir), Path(cache_dir)
    files = _source_files(raw_dir, sample)
    selected = _selected_shards(files, max_events)
    n_events = sum(take for _, take in selected)
    if n_events < 3:
        raise ValueError("At least three events are required for train/val/test")
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / sample
    if destination.exists():
        raise FileExistsError(f"Cache already exists: {destination}; move/remove it before reprocessing")
    with tempfile.TemporaryDirectory(prefix=f".{sample}-", dir=cache_dir) as temporary:
        output = Path(temporary)
        metadata = {}
        for level in LEVELS:
            counts = _count_particles(selected, level)
            offsets = np.empty(n_events + 1, dtype=np.int64)
            offsets[0] = 0
            np.cumsum(counts, out=offsets[1:])
            metadata.update(_write_level(selected, level, output, offsets))
        rng = np.random.default_rng(int(seed) + sum(sample.encode("ascii")))
        permutation = rng.permutation(n_events)
        n_train = int(round(train_fraction * n_events))
        n_val = int(round(val_fraction * n_events))
        split = np.empty(n_events, dtype=np.uint8)
        split[permutation[:n_train]] = SPLITS["train"]
        split[permutation[n_train:n_train + n_val]] = SPLITS["val"]
        split[permutation[n_train + n_val:]] = SPLITS["test"]
        metadata["split"] = split
        np.savez_compressed(output / "metadata.npz", **metadata)
        manifest = {
            "sample": sample, "n_events": n_events,
            "full_dataset": max_events is None, "max_events": max_events,
            "source_files": [{"name": path.name, "rows_used": take} for path, take in selected],
            "source_record": "https://doi.org/10.5281/zenodo.3548091",
            "seed": seed, "split_counts": {name: int((split == code).sum()) for name, code in SPLITS.items()},
            "train_fraction": train_fraction, "val_fraction": val_fraction,
            "particle_features": ["pt_GeV", "delta_y", "delta_phi", "pid_code"],
            "global_features": ["log_jet_pt_GeV", "jet_y", "log1p_full_multiplicity", "jet_mass_GeV"],
            "observable_names": list(OBSERVABLE_NAMES),
            "full_particle_counts": {level: int(np.load(output / f"{level}_offsets.npy")[-1])
                                     for level in LEVELS},
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(output, destination)
    print(f"prepared {sample}: {n_events} paired jets at {destination}", flush=True)
    return destination


class JetDataset:
    """Random-access particle sets for one level and split.

    ``sample='Herwig', level='gen'`` requires ``allow_target_truth=True`` and
    should be instantiated only inside blind evaluation.  ``max_particles``
    caps the pT-sorted set at access time; the cache always keeps every particle.
    """

    def __init__(self, cache_dir: str | Path, sample: str = "Pythia26", split: str = "train",
                 level: str = "sim", max_particles: Optional[int] = None,
                 allow_target_truth: bool = False):
        sample = SAMPLE_ALIASES.get(sample, sample)
        if sample not in SAMPLES or level not in LEVELS:
            raise ValueError(f"Unknown sample={sample!r} or level={level!r}")
        if sample == "Herwig" and level == "gen" and not allow_target_truth:
            raise PermissionError("Herwig gen is target truth; pass allow_target_truth=True only in blind evaluation")
        if split not in SPLITS and split != "all":
            raise ValueError(f"Unknown split {split}; choose train, val, test, or all")
        if max_particles == 0:
            max_particles = None
        if max_particles is not None and max_particles <= 0:
            raise ValueError("max_particles must be positive or None")
        self.cache_dir = Path(cache_dir)
        self.sample, self.split, self.level = sample, split, level
        self.max_particles = max_particles
        self.observable_names = OBSERVABLE_NAMES
        base = self.root = self.cache_dir / sample
        with np.load(base / "metadata.npz", allow_pickle=False) as metadata:
            split_codes = metadata["split"]
            self.indices = np.arange(len(split_codes), dtype=np.int64) if split == "all" else np.flatnonzero(
                split_codes == SPLITS[split]).astype(np.int64)
            self.jets = metadata[f"{level}_jets"].astype(np.float32, copy=True)
            self.observables = {name: metadata[f"{level}_obs_{name}"].astype(np.float32, copy=True)
                                for name in OBSERVABLE_NAMES}
        self.nominal_weights = np.ones(len(split_codes), dtype=np.float64)
        self.event_index = np.arange(len(split_codes), dtype=np.int64)
        self.particles = np.load(base / f"{level}_particles.npy", mmap_mode="r", allow_pickle=False)
        self.offsets = np.load(base / f"{level}_offsets.npy", mmap_mode="r", allow_pickle=False)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> dict:
        import torch
        index = int(self.indices[position])
        begin, end = int(self.offsets[index]), int(self.offsets[index + 1])
        cap_end = end if self.max_particles is None else min(end, begin + self.max_particles)
        particles = np.array(self.particles[begin:cap_end], dtype=np.float32, copy=True)
        full_pt = float(self.particles[begin:end, 0].sum())
        dropped = float(self.particles[cap_end:end, 0].sum() / full_pt) if full_pt > 0 else 0.0
        jet = self.jets[index]
        full_multiplicity = end - begin
        global_features = np.array((np.log(jet[0]), jet[1], np.log1p(full_multiplicity), jet[3]),
                                   dtype=np.float32)
        event_index = torch.tensor(index, dtype=torch.long)
        return {
            "particles": torch.from_numpy(particles),
            "mask": torch.ones(len(particles), dtype=torch.bool),
            "global": torch.from_numpy(global_features),
            "jets": torch.from_numpy(jet.copy()),
            "observables": {name: torch.tensor(float(values[index]), dtype=torch.float32)
                            for name, values in self.observables.items()},
            "index": event_index,
            "event_index": event_index,
            "dropped_pt_fraction": torch.tensor(dropped, dtype=torch.float32),
        }


class PairedJetDataset:
    """Matched generator and detector jets with the same row index and split."""

    def __init__(self, cache_dir: str | Path, sample: str = "Pythia26", split: str = "train",
                 max_particles: Optional[int] = None, allow_target_truth: bool = False):
        self.gen = JetDataset(cache_dir, sample, split, "gen", max_particles, allow_target_truth)
        self.sim = JetDataset(cache_dir, sample, split, "sim", max_particles, allow_target_truth)
        if not np.array_equal(self.gen.indices, self.sim.indices):
            raise RuntimeError("Gen and sim splits do not match")
        self.indices = self.gen.indices
        self.nominal_weights = self.gen.nominal_weights
        self.sample, self.split = self.gen.sample, split

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> dict:
        gen, sim = self.gen[position], self.sim[position]
        return {"gen": gen, "sim": sim, "index": gen["index"], "event_index": gen["event_index"]}


def jet_collate(batch: list[dict]) -> dict:
    """Pad to the longest jet in this batch; masks come from pT, never PID."""
    import torch
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    length = max(1, max(item["particles"].shape[0] for item in batch))
    particles = torch.zeros((len(batch), length, 4), dtype=torch.float32)
    mask = torch.zeros((len(batch), length), dtype=torch.bool)
    for i, item in enumerate(batch):
        count = item["particles"].shape[0]
        particles[i, :count] = item["particles"]
        mask[i, :count] = item["mask"]
    return {
        "particles": particles,
        "mask": mask,
        "global": torch.stack([item["global"] for item in batch]),
        "jets": torch.stack([item["jets"] for item in batch]),
        "observables": {name: torch.stack([item["observables"][name] for item in batch])
                        for name in OBSERVABLE_NAMES},
        "index": torch.stack([item["index"] for item in batch]),
        "event_index": torch.stack([item["event_index"] for item in batch]),
        "dropped_pt_fraction": torch.stack([item["dropped_pt_fraction"] for item in batch]),
    }


def paired_collate(batch: list[dict]) -> dict:
    import torch
    return {
        "gen": jet_collate([item["gen"] for item in batch]),
        "sim": jet_collate([item["sim"] for item in batch]),
        "index": torch.stack([item["index"] for item in batch]),
        "event_index": torch.stack([item["event_index"] for item in batch]),
    }

OBSERVABLE_NAMES_BY_LEVEL = {level: OBSERVABLE_NAMES for level in LEVELS}


def validate_cache(cache_dir: str | Path, production: bool = True) -> dict:
    """Check paired arrays, split membership and the fixed input schema."""
    manifests = {}
    for sample in SAMPLES:
        root = Path(cache_dir) / sample
        manifest = json.loads((root / "manifest.json").read_text())
        n = manifest["n_events"]
        if manifest.get("sample") != sample:
            raise ValueError(f"Wrong sample in {root}")
        if production and manifest.get("full_dataset") is False:
            raise ValueError("Paper reproduction requires the full leading-jet samples")
        with np.load(root / "metadata.npz", allow_pickle=False) as metadata:
            split = metadata["split"]
            if split.shape != (n,) or not np.isin(split, tuple(SPLITS.values())).all():
                raise ValueError(f"Invalid split in {root}")
            if manifest["split_counts"] != {key: int((split == value).sum()) for key, value in SPLITS.items()}:
                raise ValueError(f"Split counts changed in {root}")
            for level in LEVELS:
                if metadata[f"{level}_jets"].shape != (n, 4):
                    raise ValueError(f"Invalid {level} jets in {root}")
                for name in OBSERVABLE_NAMES:
                    if metadata[f"{level}_obs_{name}"].shape != (n,):
                        raise ValueError(f"Invalid observable {name} in {root}")
                offsets = np.load(root / f"{level}_offsets.npy", mmap_mode="r", allow_pickle=False)
                particles = np.load(root / f"{level}_particles.npy", mmap_mode="r", allow_pickle=False)
                if (offsets.shape != (n + 1,) or offsets[0] != 0 or np.any(np.diff(offsets) <= 0)
                        or particles.shape != (int(offsets[-1]), 4)):
                    raise ValueError(f"Invalid ragged {level} particles in {root}")
        manifests[sample] = manifest
    for key in ("seed", "train_fraction", "val_fraction"):
        if manifests["Pythia26"][key] != manifests["Herwig"][key]:
            raise ValueError(f"Source/target mismatch: {key}")
    return manifests
