"""Paired tHj events: all source CP angles, target angle 45 degrees.

Raw rows are (angle, three parton four-vectors, reconstructed four-vectors),
with momenta (E, px, py, pz) in GeV. Eight reconstructed slots are retained.
The CP angle is not a network feature. Target partons are evaluation only.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

SAMPLES = ("source", "target")
SAMPLE_ALIASES = {"source": "source", "Source": "source", "Pythia26": "source",
                  "target": "target", "Target": "target", "Herwig": "target"}
LEVELS = ("gen", "sim")
SPLITS = {"train": 0, "val": 1, "test": 2}
FILENAMES = {"source": "nompi_sampled_new.h5", "target": "cp_vio_yukawa_nompi_fixed.h5"}
MAX_RECO_OBJECTS = 8
MOMENTUM_SCALES = {"gen": 450.0, "sim": 140.0}
OBJECT_NAMES = {
    "gen": ("top", "higgs", "jet"),
    "sim": ("photon1", "photon2", "bjet", "jet1", "jet2", "jet3", "jet4", "jet5"),
}
OBJECT_SYMBOLS = {
    "gen": ("t", "H", "j"),
    "sim": (r"\gamma_1", r"\gamma_2", "j_b", "j_1", "j_2", "j_3", "j_4", "j_5"),
}
OBJECT_TYPES = {"gen": (0, 1, 2), "sim": (0, 1, 2, 3, 3, 3, 3, 3)}
TYPE_NAMES = {"gen": ("top", "higgs", "parton_jet"),
              "sim": ("leading_photon", "subleading_photon", "b_jet", "light_jet")}
DELTA_PAIRS = {"gen": ((0, 1), (1, 2), (0, 2)),
               "sim": ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5))}


def observable_specs(level: str) -> dict:
    """All upstream component/kinematic/pair observables, with stable names."""
    if level not in LEVELS:
        raise ValueError(f"Unknown level: {level}")
    specs = {}
    for name, symbol in zip(OBJECT_NAMES[level], OBJECT_SYMBOLS[level]):
        for coordinate, tex in (("energy", "E"), ("px", "p_x"), ("py", "p_y"),
                                ("pz", "p_z"), ("pt", "p_T"), ("phi", r"\phi"),
                                ("eta", r"\eta")):
            unit = "GeV" if coordinate in ("energy", "px", "py", "pz", "pt") else None
            specs[f"{name}_{coordinate}"] = {
                "label": rf"${{{tex}}}_{{{symbol}}}$" + (" [GeV]" if unit else ""),
                "unit": unit,
                "limits": [-float(np.pi), float(np.pi)] if coordinate == "phi" else None,
                "logy": coordinate != "phi",
                "quantiles": [0.0001 if coordinate in ("energy", "pt") else 0.001, 0.999],
            }
    for first, second in DELTA_PAIRS[level]:
        a, b = OBJECT_NAMES[level][first], OBJECT_NAMES[level][second]
        sa, sb = OBJECT_SYMBOLS[level][first], OBJECT_SYMBOLS[level][second]
        for coordinate, tex in (("dphi", r"\Delta\phi"), ("deta", r"\Delta\eta"),
                                ("dr", r"\Delta R")):
            specs[f"{a}_{b}_{coordinate}"] = {
                "label": rf"${tex}_{{{sa},{sb}}}$", "unit": None,
                "limits": [-float(np.pi), float(np.pi)] if coordinate == "dphi" else None,
                "logy": False, "quantiles": [0.0 if coordinate == "dr" else 0.001, 0.999],
            }
    if level == "gen":
        for name in ("x1", "x2"):
            specs[name] = {"label": rf"$x_{{{name[-1]}}}$", "unit": None,
                           "limits": None, "logy": True, "quantiles": [0.0001, 0.999]}
    return specs


OBSERVABLE_NAMES_BY_LEVEL = {level: tuple(observable_specs(level)) for level in LEVELS}


def compute_observables(momenta: np.ndarray, level: str, sqrt_s: float = 13000.0) -> dict:
    """Compute upstream observables in GeV; absent objects are NaN, not zero.

    asinh(pz/pT) is algebraically pseudorapidity and avoids arctanh rounding
    to infinity for a finite, very forward object. Exactly beam-aligned
    objects retain their natural infinities; undefined eta is NaN.
    """
    p = np.asarray(momenta, dtype=np.float64)
    expected = len(OBJECT_NAMES[level])
    if p.ndim != 3 or p.shape[1:] != (expected, 4):
        raise ValueError(f"Expected {level} four-vectors (N,{expected},4), got {p.shape}")
    mask = p[..., 0] > 0
    values = {}
    pt = np.hypot(p[..., 1], p[..., 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = np.arcsinh(p[..., 3] / pt)
    phi = np.arctan2(p[..., 2], p[..., 1])
    coordinates = dict(energy=p[..., 0], px=p[..., 1], py=p[..., 2], pz=p[..., 3],
                       pt=pt, phi=phi, eta=eta)
    for i, name in enumerate(OBJECT_NAMES[level]):
        for key, array in coordinates.items():
            values[f"{name}_{key}"] = np.where(mask[:, i], array[:, i], np.nan)
    for i, j in DELTA_PAIRS[level]:
        a, b = OBJECT_NAMES[level][i], OBJECT_NAMES[level][j]
        both = mask[:, i] & mask[:, j]
        dphi = (phi[:, i] - phi[:, j] + np.pi) % (2 * np.pi) - np.pi
        with np.errstate(invalid="ignore"):
            deta = eta[:, i] - eta[:, j]
        values[f"{a}_{b}_dphi"] = np.where(both, dphi, np.nan)
        values[f"{a}_{b}_deta"] = np.where(both, deta, np.nan)
        values[f"{a}_{b}_dr"] = np.where(both, np.hypot(dphi, deta), np.nan)
    if level == "gen":
        energy, pz = p[..., 0].sum(axis=1), p[..., 3].sum(axis=1)
        values["x1"], values["x2"] = (energy + pz) / sqrt_s, (energy - pz) / sqrt_s
    return values


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hdf_info(path: Path) -> tuple[str, int]:
    import pandas as pd
    with pd.HDFStore(path, mode="r") as store:
        keys = store.keys()
        if len(keys) != 1:
            raise ValueError(f"Expected exactly one pandas HDF dataset in {path}; found {keys}")
        storer = store.get_storer(keys[0])
        nrows = storer.nrows
        if nrows is None:
            nrows = storer.shape[0]
        return keys[0], int(nrows)


def _hdf_chunks(path: Path, key: str, nrows: int, chunk_size: int):
    import pandas as pd
    with pd.HDFStore(path, mode="r") as store:
        for start in range(0, nrows, chunk_size):
            array = store.select(key, start=start, stop=min(start + chunk_size, nrows)).to_numpy()
            if array.ndim != 2 or array.dtype.kind not in "fiu" or array.shape[1] < 45 or (array.shape[1] - 13) % 4:
                raise ValueError(f"Invalid upstream Yukawa row layout in {path}: {array.shape}, {array.dtype}")
            yield start, array


def deterministic_splits(n_events: int, sample: str, seed: int = 12345,
                         train_fraction: float = .75, val_fraction: float = .10) -> np.ndarray:
    """Leading-jet RNG/permutation/rounding convention, with sample-name salt."""
    if sample not in SAMPLES or n_events < 3:
        raise ValueError("Known sample and at least three events are required")
    if not 0 < train_fraction < 1 or not 0 < val_fraction < 1 or train_fraction + val_fraction >= 1:
        raise ValueError("Fractions must leave nonempty train, val, and test splits")
    n_train, n_val = round(n_events * train_fraction), round(n_events * val_fraction)
    if min(n_train, n_val, n_events - n_train - n_val) < 1:
        raise ValueError("Dataset too small for three nonempty splits")
    permutation = np.random.default_rng(int(seed) + sum(sample.encode("ascii"))).permutation(n_events)
    splits = np.empty(n_events, dtype=np.uint8)
    splits[permutation[:n_train]] = SPLITS["train"]
    splits[permutation[n_train:n_train + n_val]] = SPLITS["val"]
    splits[permutation[n_train + n_val:]] = SPLITS["test"]
    return splits


class _SequentialNpyWriter:
    """Stream complete NPY arrays without a writable memory mapping.

    Cache construction writes selected events in order, so only contiguous
    row slices are needed. Readers still use standard read-only NPY mmap.
    """

    def __init__(self, path, dtype, shape):
        self.dtype, self.shape = np.dtype(dtype), tuple(shape)
        self.cursor = 0
        self.stream = Path(path).open("wb")
        np.lib.format.write_array_header_2_0(self.stream, {
            "descr": np.lib.format.dtype_to_descr(self.dtype),
            "fortran_order": False, "shape": self.shape})

    def __setitem__(self, selection, values):
        if (not isinstance(selection, slice) or selection.step not in (None, 1)
                or selection.start != self.cursor):
            raise ValueError("NPY cache writes must be contiguous and ordered")
        block = np.ascontiguousarray(values, dtype=self.dtype)
        stop = selection.stop
        if (stop is None or stop > self.shape[0]
                or block.shape != (stop - self.cursor, *self.shape[1:])):
            raise ValueError("NPY cache write shape differs from its declared slice")
        self.stream.write(block.tobytes(order="C"))
        self.cursor = stop

    def flush(self):
        if self.cursor != self.shape[0]:
            raise RuntimeError(f"Incomplete NPY cache: {self.cursor}/{self.shape[0]} rows")
        self.stream.flush()
        self.stream.close()


def prepare_dataset(raw_dir: str | Path, cache_dir: str | Path, sample: str,
                    max_events: int | None = None, seed: int = 12345,
                    train_fraction: float = .75, val_fraction: float = .10,
                    data_angle: float = 45.0, chunk_size: int = 65536,
                    test_fixture: bool = False) -> Path:
    """Stream a raw pandas HDF into an atomic, auditable, memory-mapped cache.

    max_events limits selected rows (after angle filtering); -1 means all.
    A fixture marker exists only for tests and is rejected by production jobs.
    """
    sample = SAMPLE_ALIASES.get(sample, sample)
    if sample not in SAMPLES:
        raise ValueError(f"Unknown sample: {sample}")
    if max_events == -1:
        max_events = None
    if max_events is not None and max_events <= 0:
        raise ValueError("max_events must be positive, None, or -1")
    if chunk_size <= 0 or not np.isfinite(data_angle):
        raise ValueError("chunk_size must be positive and data_angle finite")
    raw_dir, cache_dir = Path(raw_dir), Path(cache_dir)
    path = raw_dir / FILENAMES[sample]
    if not path.is_file():
        raise FileNotFoundError(f"Missing real Yukawa input {path}. Supply the AUSSIE raw HDF files; no surrogate data are generated.")
    destination = cache_dir / sample
    if destination.exists():
        raise FileExistsError(f"Cache already exists: {destination}; use a new cache directory")
    key, n_raw = _hdf_info(path)
    event_ids = []
    for start, rows in _hdf_chunks(path, key, n_raw, chunk_size):
        if not np.isfinite(rows[:, 0]).all():
            raise ValueError(f"Nonfinite CP-angle condition in {path}")
        selected = np.flatnonzero(rows[:, 0] == data_angle) if sample == "target" else np.arange(len(rows))
        event_ids.append(selected.astype(np.int64) + start)
    event_ids = np.concatenate(event_ids) if event_ids else np.empty(0, dtype=np.int64)
    if max_events is not None:
        event_ids = event_ids[:max_events]
    n_events = len(event_ids)
    splits = deterministic_splits(n_events, sample, seed, train_fraction, val_fraction)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{sample}-", dir=cache_dir) as temporary:
        output = Path(temporary)
        arrays = {level: _SequentialNpyWriter(output / f"{level}_momenta.npy",
                   dtype=np.float32, shape=(n_events, len(OBJECT_NAMES[level]), 4)) for level in LEVELS}
        masks = {level: _SequentialNpyWriter(output / f"{level}_mask.npy", dtype=np.bool_,
                  shape=(n_events, len(OBJECT_NAMES[level]))) for level in LEVELS}
        observables = {level: {name: _SequentialNpyWriter(output / f"{level}_obs_{name}.npy",
                       dtype=np.float64, shape=(n_events,)) for name in OBSERVABLE_NAMES_BY_LEVEL[level]}
                       for level in LEVELS}
        angles = _SequentialNpyWriter(output / "angles.npy", dtype=np.float64, shape=(n_events,))
        cursor, available_reco, extra_reco_objects = 0, None, 0
        for start, rows in _hdf_chunks(path, key, n_raw, chunk_size):
            left, right = np.searchsorted(event_ids, (start, start + len(rows)))
            if left == right:
                continue
            selected = rows[event_ids[left:right] - start]
            available_reco = (selected.shape[1] - 13) // 4
            reco_all = selected[:, 13:].reshape(len(selected), available_reco, 4)
            extra_reco_objects += int(np.count_nonzero(reco_all[:, MAX_RECO_OBJECTS:, 0] > 0))
            levels = {"gen": selected[:, 1:13].reshape(-1, 3, 4), "sim": reco_all[:, :MAX_RECO_OBJECTS]}
            for level, p in levels.items():
                if not np.isfinite(p).all() or np.any(p[..., 0] < 0):
                    raise ValueError(f"Nonfinite momentum or negative energy in {path}, rows {start}:{start + len(rows)}")
                mask = p[..., 0] > 0
                if np.any(~mask.any(axis=1)) or (level == "gen" and not mask.all()):
                    raise ValueError(f"Empty event or missing truth parton in {path}")
                if np.any(p[~mask] != 0):
                    raise ValueError(f"Nonzero momentum in zero-energy padding in {path}")
                cast = np.asarray(p, dtype=np.float32)
                if not np.isfinite(cast).all():
                    raise ValueError(f"Momenta overflow float32 in {path}")
                arrays[level][left:right], masks[level][left:right] = cast, mask
                for name, values in compute_observables(cast, level).items():
                    observables[level][name][left:right] = values
            angles[left:right] = selected[:, 0]
            cursor += len(selected)
        if cursor != n_events:
            raise RuntimeError(f"Wrote {cursor} events, expected {n_events}")
        for array in list(arrays.values()) + list(masks.values()) + [angles] + [a for obs in observables.values() for a in obs.values()]:
            array.flush()
        np.save(output / "event_ids.npy", event_ids)
        np.save(output / "split.npy", splits)
        # Existing checkpoint-weight export reads split membership from this
        # lightweight metadata container. No target truth is included.
        np.savez_compressed(output / "metadata.npz", split=splits, event_index=event_ids)
        manifest = {
            "schema_version": 1, "process": "yukawa_tHj", "sample": sample, "n_events": n_events,
            "provenance_kind": "test_fixture" if test_fixture else "raw_hdf",
            "source_file": {"path": str(path.resolve()), "name": path.name, "size_bytes": path.stat().st_size,
                            "sha256": sha256_file(path), "hdf_key": key, "raw_rows": n_raw},
            "data_angle_degrees": data_angle if sample == "target" else None,
            "source_angle_selection": "all" if sample == "source" else "exact_equality",
            "full_dataset": max_events is None, "max_events": max_events,
            "seed": seed, "train_fraction": train_fraction, "val_fraction": val_fraction,
            "test_fraction": 1.0 - train_fraction - val_fraction,
            "split_counts": {name: int((splits == code).sum()) for name, code in SPLITS.items()},
            "split_recipe": "default_rng(seed+sum(sample.encode('ascii'))).permutation; rounded train/val counts",
            "event_ids_sha256": hashlib.sha256(event_ids.astype("<i8").tobytes()).hexdigest(),
            "split_sha256": hashlib.sha256(splits.tobytes()).hexdigest(),
            "momentum_coordinates": ["E", "px", "py", "pz"], "momentum_unit": "GeV",
            "max_reco_objects": MAX_RECO_OBJECTS, "raw_reco_slots": available_reco,
            "discarded_extra_reco_objects": extra_reco_objects,
            "object_names": OBJECT_NAMES, "object_types": OBJECT_TYPES, "type_names": TYPE_NAMES,
            "momentum_scales": MOMENTUM_SCALES, "angle_is_model_input": False,
            "observable_names": OBSERVABLE_NAMES_BY_LEVEL,
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(output, destination)
    print(f"Prepared Yukawa {sample}: {n_events} paired events at {destination}", flush=True)
    return destination


class YukawaDataset:
    """One level/split. Target truth requires explicit evaluation-only opt-in."""

    def __init__(self, cache_dir: str | Path, sample: str = "source", split: str = "train",
                 level: str = "sim", max_particles: int | None = None,
                 allow_target_truth: bool = False, limit: int | None = None):
        sample = SAMPLE_ALIASES.get(sample, sample)
        if sample not in SAMPLES or level not in LEVELS:
            raise ValueError(f"Unknown sample={sample}, level={level}")
        if sample == "target" and level == "gen" and not allow_target_truth:
            raise PermissionError("Target partons are blind truth; allow_target_truth=True is for evaluation only")
        if split not in SPLITS and split != "all":
            raise ValueError(f"Unknown split {split}")
        if max_particles not in (None, 0) and max_particles < len(OBJECT_NAMES[level]):
            raise ValueError("Yukawa retains all three partons/eight upstream reco slots; no additional particle cap")
        self.cache_dir, self.sample, self.split, self.level = Path(cache_dir), sample, split, level
        base = self.root = self.cache_dir / sample
        self.manifest = json.loads((base / "manifest.json").read_text())
        if self.manifest.get("process") != "yukawa_tHj" or self.manifest.get("schema_version") != 1:
            raise ValueError(f"Unsupported Yukawa cache manifest in {base}")
        splits = np.load(base / "split.npy", allow_pickle=False)
        self.indices = np.arange(len(splits), dtype=np.int64) if split == "all" else np.flatnonzero(splits == SPLITS[split])
        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be positive or None")
            self.indices = self.indices[:limit]
        self.nominal_weights = np.ones(len(splits), dtype=np.float64)
        self.event_index = np.arange(len(splits), dtype=np.int64)
        self.event_ids = np.load(base / "event_ids.npy", mmap_mode="r", allow_pickle=False)
        self.momenta = np.load(base / f"{level}_momenta.npy", mmap_mode="r", allow_pickle=False)
        self.mask = np.load(base / f"{level}_mask.npy", mmap_mode="r", allow_pickle=False)
        self.object_types = np.asarray(OBJECT_TYPES[level], dtype=np.int64)
        self.observable_names = OBSERVABLE_NAMES_BY_LEVEL[level]
        self.observables = {name: np.load(base / f"{level}_obs_{name}.npy", mmap_mode="r", allow_pickle=False)
                            for name in self.observable_names}
        self.max_particles = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        import torch
        row = int(self.indices[position])
        p = np.array(self.momenta[row], copy=True)
        mask = np.array(self.mask[row], copy=True)
        event_id = torch.tensor(int(self.event_ids[row]), dtype=torch.long)
        particles = np.concatenate((p, self.object_types.astype(np.float32)[:, None]), axis=1)
        particles[~mask] = 0
        return {
            "particles": torch.from_numpy(particles), "mask": torch.from_numpy(mask),
            "global": torch.zeros(4, dtype=torch.float32),
            "observables": {name: torch.tensor(float(values[row]), dtype=torch.float64)
                            for name, values in self.observables.items()},
            "index": torch.tensor(row, dtype=torch.long), "event_index": event_id,
        }


class PairedYukawaDataset:
    def __init__(self, cache_dir: str | Path, sample: str = "source", split: str = "train",
                 max_particles: int | None = None, allow_target_truth: bool = False,
                 limit: int | None = None):
        self.gen = YukawaDataset(cache_dir, sample, split, "gen", max_particles, allow_target_truth, limit)
        self.sim = YukawaDataset(cache_dir, sample, split, "sim", max_particles, allow_target_truth, limit)
        if not np.array_equal(self.gen.indices, self.sim.indices) or not np.array_equal(self.gen.event_ids, self.sim.event_ids):
            raise RuntimeError("Unpaired Yukawa truth/reconstruction cache rows")
        self.indices, self.event_ids = self.gen.indices, self.gen.event_ids
        self.nominal_weights = self.gen.nominal_weights
        self.sample, self.split = self.gen.sample, split

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        gen, sim = self.gen[position], self.sim[position]
        return {"gen": gen, "sim": sim, "index": gen["index"], "event_index": gen["event_index"]}


def event_collate(batch: list[dict]) -> dict:
    import torch
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    return {key: ({name: torch.stack([item[key][name] for item in batch]) for name in batch[0][key]}
                  if key == "observables" else torch.stack([item[key] for item in batch])) for key in batch[0]}


def paired_collate(batch: list[dict]) -> dict:
    import torch
    return {"gen": event_collate([item["gen"] for item in batch]),
            "sim": event_collate([item["sim"] for item in batch]),
            "index": torch.stack([item["index"] for item in batch]),
            "event_index": torch.stack([item["event_index"] for item in batch])}


# Common dataset interface across experiments.
JetDataset = YukawaDataset
PairedJetDataset = PairedYukawaDataset
jet_collate = event_collate


def validate_cache(cache_dir: str | Path, production: bool = True) -> dict:
    """Cheap preflight: complete matching pair, provenance, split, and no fixtures."""
    cache_dir = Path(cache_dir)
    manifests = {}
    for sample in SAMPLES:
        base = cache_dir / sample
        manifest = json.loads((base / "manifest.json").read_text())
        if manifest.get("sample") != sample or manifest.get("process") != "yukawa_tHj" or manifest.get("schema_version") != 1:
            raise ValueError(f"Invalid Yukawa manifest in {base}")
        if production and (manifest.get("provenance_kind") != "raw_hdf" or not manifest.get("full_dataset")):
            raise ValueError("Production jobs require a full raw-HDF cache, not a fixture or truncated sample")
        splits = np.load(base / "split.npy", allow_pickle=False)
        ids = np.load(base / "event_ids.npy", allow_pickle=False)
        if len(splits) != manifest["n_events"] or ids.shape != splits.shape or np.any(np.diff(ids) <= 0):
            raise ValueError(f"Invalid event IDs/split length in {base}")
        if hashlib.sha256(splits.tobytes()).hexdigest() != manifest["split_sha256"] or hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() != manifest["event_ids_sha256"]:
            raise ValueError(f"Event IDs or splits changed in {base}")
        with np.load(base / "metadata.npz", allow_pickle=False) as metadata:
            if not np.array_equal(metadata["split"], splits) or not np.array_equal(metadata["event_index"], ids):
                raise ValueError(f"Checkpoint-export metadata differs from event IDs/splits in {base}")
        if manifest["split_counts"] != {name: int((splits == code).sum()) for name, code in SPLITS.items()}:
            raise ValueError(f"Split counts changed in {base}")
        for level in LEVELS:
            momenta = np.load(base / f"{level}_momenta.npy", mmap_mode="r", allow_pickle=False)
            mask = np.load(base / f"{level}_mask.npy", mmap_mode="r", allow_pickle=False)
            if momenta.shape != (len(ids), len(OBJECT_NAMES[level]), 4) or mask.shape != momenta.shape[:2]:
                raise ValueError(f"Invalid {level} array shapes in {base}")
            for name in OBSERVABLE_NAMES_BY_LEVEL[level]:
                if np.load(base / f"{level}_obs_{name}.npy", mmap_mode="r", allow_pickle=False).shape != (len(ids),):
                    raise ValueError(f"Invalid observable {name} in {base}")
        manifests[sample] = manifest
    for key in ("seed", "train_fraction", "val_fraction", "max_reco_objects"):
        if manifests["source"][key] != manifests["target"][key]:
            raise ValueError(f"Source/target cache mismatch: {key}")
    if manifests["source"]["source_file"]["sha256"] == manifests["target"]["source_file"]["sha256"]:
        raise ValueError("Source and target must be separate raw samples")
    return manifests


def write_cache_manifest(cache_dir: str | Path) -> dict:
    """Record a complete two-sample preparation only after both caches validate."""
    cache_dir = Path(cache_dir)
    samples = validate_cache(cache_dir, production=False)
    manifest = {
        "schema_version": 1, "process": "yukawa_tHj",
        "provenance_kind": "raw_hdf" if all(s["provenance_kind"] == "raw_hdf" for s in samples.values()) else "test_fixture",
        "full_dataset": all(s["full_dataset"] for s in samples.values()),
        "samples": {sample: {"path": f"{sample}/manifest.json",
                    "manifest_sha256": sha256_file(cache_dir / sample / "manifest.json")}
                    for sample in SAMPLES},
        "seed": samples["source"]["seed"],
        "train_fraction": samples["source"]["train_fraction"],
        "val_fraction": samples["source"]["val_fraction"],
        "data_angle_degrees": samples["target"]["data_angle_degrees"],
    }
    temporary = cache_dir / ".manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary, cache_dir / "manifest.json")
    return manifest
