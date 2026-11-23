"""Matched-selection H1 full events with paired RAPGAP/DJANGOH truth and reco.

The original H1Unfold HDF files are read in bounded chunks and remain untouched.
Only rows passing BOTH supplied reconstruction and generator selections enter
this conditional closure benchmark. No acceptance or fake correction is implied.
The shared row split is applied before training. Target truth is access-gated.

Particles are stored as ragged float32 [pT GeV, eta, phi, charge, is_electron].
All nonpadding hadrons are retained, followed by the scattered-lepton token.
The PFNs perform feature scaling and ignore the separate event globals.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import h5py
import numpy as np

from .h1_physics import compute_observables, observable_specs

SAMPLES = ("source", "target")
LEVELS = ("gen", "sim")
SPLITS = {"train": 0, "val": 1, "test": 2}
PERIODS = ("Eminus06", "Eplus0607")
DEFAULT_PERIODS = ("Eminus06",)
GENERATORS = {"source": "Rapgap", "target": "Djangoh"}
SAMPLE_ALIASES = {"source": "source", "Rapgap": "source", "Pythia26": "source",
                  "target": "target", "Djangoh": "target", "Herwig": "target"}
HDF_LEVEL = {"gen": "gen", "sim": "reco"}
PARTICLE_FEATURES = ("pt_GeV", "eta", "phi", "charge", "is_electron")
OBSERVABLE_NAMES_BY_LEVEL = {level: tuple(observable_specs(level)) for level in LEVELS}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def deterministic_splits(n_events, sample, seed=12345, train_fraction=.75, val_fraction=.10):
    """Same permutation, sample salt and rounding convention as leading jets."""
    if sample not in SAMPLES or n_events < 3:
        raise ValueError("Known sample and at least three events are required")
    if not 0 < train_fraction < 1 or not 0 < val_fraction < 1 or train_fraction + val_fraction >= 1:
        raise ValueError("Fractions must leave nonempty train, validation and test samples")
    n_train, n_val = round(n_events * train_fraction), round(n_events * val_fraction)
    if min(n_train, n_val, n_events - n_train - n_val) < 1:
        raise ValueError("Too few events for nonempty train, validation and test samples")
    permutation = np.random.default_rng(int(seed) + sum(sample.encode("ascii"))).permutation(n_events)
    split = np.empty(n_events, dtype=np.uint8)
    split[permutation[:n_train]] = 0
    split[permutation[n_train:n_train + n_val]] = 1
    split[permutation[n_train + n_val:]] = 2
    return split


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def ensure_mmap_supported(cache_dir):
    """Check cache-filesystem support before scanning the input files."""
    root = Path(cache_dir).resolve()
    operation = "create probe directory"
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".mmap-probe-", dir=root) as temporary:
            directory = Path(temporary)
            expected = np.arange(15, dtype=np.float32).reshape(3, 5)
            for kind in ("npy", "binary"):
                path = directory / ("probe.npy" if kind == "npy" else "probe.bin")
                operation = f"write {kind} mmap"
                array = (np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                                  shape=expected.shape) if kind == "npy"
                         else np.memmap(path, mode="w+", dtype=np.float32, shape=expected.shape))
                try:
                    array[:] = expected
                    array.flush()
                finally:
                    array._mmap.close()
                operation = f"read {kind} mmap"
                array = (np.load(path, mmap_mode="r", allow_pickle=False) if kind == "npy"
                         else np.memmap(path, mode="r", dtype=np.float32, shape=expected.shape))
                try:
                    if not np.array_equal(array, expected):
                        raise OSError("Mapped array contents did not survive reopening")
                finally:
                    array._mmap.close()
    except OSError as error:
        raise RuntimeError(
            f"H1 cache filesystem failed to {operation} at {root}: {error}. "
            "Choose a local or shared filesystem with read/write mmap support."
        ) from error
    return {"path": str(root), "status": "supported", "npy_read_write": True,
            "binary_read_write": True}


def _file_info(path):
    stat = path.stat()
    with h5py.File(path, "r", locking=False) as handle:
        expected = {f"{level}_{kind}_features" for level in ("gen", "reco") for kind in ("event", "particle")}
        if not expected <= set(handle):
            raise ValueError(f"Missing matched H1 datasets in {path}; public OmniLearned classification files are insufficient")
        n = len(handle["reco_event_features"])
        if n == 0:
            raise ValueError(f"Empty raw H1 sample: {path}")
        for level, width in (("reco", 7), ("gen", 6)):
            events, particles = handle[f"{level}_event_features"], handle[f"{level}_particle_features"]
            if events.shape != (n, width) or particles.ndim != 3 or particles.shape[0] != n or particles.shape[-1] != 4:
                raise ValueError(f"Unpaired rows or incorrect upstream layout in {path}")
        return {"path": str(path.resolve()), "name": path.name, "raw_rows": n,
                "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                "datasets": {k: {"shape": list(handle[k].shape), "dtype": str(handle[k].dtype)} for k in expected}}


def _selected_plan(raw_dir, sample, periods, max_events, chunk_size):
    plan = []
    remaining = max_events
    for period in periods:
        path = raw_dir / f"{GENERATORS[sample]}_{period}.h5"
        info = _file_info(path)
        chosen = []
        categories = {"both": 0, "reco_only": 0, "gen_only": 0, "neither": 0}
        with h5py.File(path, "r", locking=False) as handle:
            for begin in range(0, info["raw_rows"], chunk_size):
                reco = handle["reco_event_features"][begin:begin + chunk_size]
                gen = handle["gen_event_features"][begin:begin + chunk_size]
                if not np.isin(reco[:, -1], (0, 1)).all() or not np.isin(gen[:, -1], (0, 1)).all():
                    raise ValueError(f"Nonbinary selection flag in {path}")
                r, g = reco[:, -1] == 1, gen[:, -1] == 1
                for category, mask in (("both", r & g), ("reco_only", r & ~g),
                                       ("gen_only", ~r & g), ("neither", ~r & ~g)):
                    categories[category] += int(mask.sum())
                rows = np.flatnonzero(r & g).astype(np.int64) + begin
                if remaining is not None:
                    rows = rows[:remaining]
                    remaining -= len(rows)
                chosen.append(rows)
                if remaining == 0:
                    break
        rows = np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)
        info.update(period=period, period_id=PERIODS.index(period), selected_rows=len(rows),
                    scanned_selection_counts=categories,
                    selection_scan_complete=(remaining != 0 or begin + chunk_size >= info["raw_rows"]))
        plan.append((path, info, rows))
        if remaining == 0:
            break
    return plan


def make_particles(hadrons, event_features, period):
    """Return padded particle tokens and mask, preserving a distinct lepton token."""
    h = np.asarray(hadrons, dtype=np.float32)
    events = np.asarray(event_features, dtype=np.float64)
    if period not in PERIODS:
        raise ValueError("Unknown H1 beam period")
    if h.ndim != 3 or h.shape[-1] != 4 or events.shape[0] != len(h) or events.shape[1] < 5:
        raise ValueError("Invalid H1 particle/event shapes")
    if np.any(h[..., 0] < 0):
        raise ValueError("Negative hadron pT")
    mask = h[..., 0] > 0
    if not np.isfinite(h[mask]).all() or not np.isfinite(events[:, :5]).all():
        raise ValueError("Nonfinite physical H1 input")
    ep = events[:, 2:5]
    ept = np.hypot(ep[:, 0], ep[:, 1])
    if np.any(ept <= 0):
        raise ValueError("Selected scattered lepton has nonpositive pT")
    output = np.zeros((len(h), h.shape[1] + 1, 5), dtype=np.float32)
    output[:, :-1, :4] = np.where(mask[..., None], h, 0)
    output[:, :-1, 2] = (output[:, :-1, 2] + np.pi) % (2 * np.pi) - np.pi
    output[:, -1, 0] = ept
    output[:, -1, 1] = np.arcsinh(ep[:, 2] / ept)
    output[:, -1, 2] = np.arctan2(ep[:, 1], ep[:, 0])
    output[:, -1, 3] = -1 if period == "Eminus06" else 1
    output[:, -1, 4] = 1
    return output, np.concatenate((mask, np.ones((len(h), 1), dtype=bool)), axis=1)


def prepare_dataset(raw_dir: str | Path, cache_dir: str | Path, sample: str,
                    max_events: int | None = None, seed: int = 12345,
                    train_fraction: float = .75, val_fraction: float = .10,
                    periods=DEFAULT_PERIODS, chunk_size: int = 8192,
                    test_fixture: bool = False) -> Path:
    sample = SAMPLE_ALIASES.get(sample, sample)
    if sample not in SAMPLES or not periods or len(set(periods)) != len(periods) or not set(periods) <= set(PERIODS):
        raise ValueError("Unknown sample or invalid periods")
    periods = tuple(sorted(periods, key=PERIODS.index))
    if max_events == -1:
        max_events = None
    if (max_events is not None and max_events <= 0) or chunk_size <= 0:
        raise ValueError("Positive event limit/chunk size required; -1 means all events")
    raw_dir, cache_dir = Path(raw_dir), Path(cache_dir)
    destination = cache_dir / sample
    if destination.exists():
        raise FileExistsError(f"Cache exists: {destination}; use a new cache directory")
    ensure_mmap_supported(cache_dir)
    plan = _selected_plan(raw_dir, sample, periods, max_events, chunk_size)
    n_events = sum(len(rows) for _, _, rows in plan)
    split = deterministic_splits(n_events, sample, seed, train_fraction, val_fraction)
    cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f".{sample}-", dir=cache_dir) as directory:
        output = Path(directory)

        def allocate(name, dtype, shape):
            return np.lib.format.open_memmap(output / (name + ".npy"), mode="w+", dtype=dtype, shape=shape)

        offsets = {level: allocate(level + "_offsets", np.int64, (n_events + 1,)) for level in LEVELS}
        event_features = {level: allocate(level + "_event_features", np.float32, (n_events, 5)) for level in LEVELS}
        obs = {level: {name: allocate(level + "_obs_" + name, np.float32, (n_events,))
                      for name in OBSERVABLE_NAMES_BY_LEVEL[level]} for level in LEVELS}
        base_weights = allocate("base_weights", np.float64, (n_events,))
        event_ids = allocate("event_ids", np.int64, (n_events,))
        raw_rows = allocate("raw_rows", np.int64, (n_events,))
        period_ids = allocate("period_ids", np.uint8, (n_events,))
        cursors = {level: 0 for level in LEVELS}
        for level in LEVELS:
            offsets[level][0] = 0
        handles = {level: (output / (level + "_particles.bin")).open("wb") for level in LEVELS}
        row_cursor = 0
        try:
            for path, info, selected_rows in plan:
                with h5py.File(path, "r", locking=False) as handle:
                    # Read each raw constituent slab only once. Empty selected slabs are skipped.
                    for begin in range(0, info["raw_rows"], chunk_size):
                        end = min(begin + chunk_size, info["raw_rows"])
                        left, right = np.searchsorted(selected_rows, (begin, end))
                        if left == right:
                            continue
                        rows = selected_rows[left:right]
                        local = rows - begin
                        count = len(rows)
                        destination_rows = slice(row_cursor, row_cursor + count)
                        reco_events = handle["reco_event_features"][begin:end][local]
                        weights = reco_events[:, 5].astype(np.float64)
                        if not np.isfinite(weights).all() or np.any(weights <= 0):
                            raise ValueError(f"Nonpositive/nonfinite simulation weight in {path}")
                        base_weights[destination_rows] = weights
                        raw_rows[destination_rows] = rows
                        period_ids[destination_rows] = info["period_id"]
                        if np.any(rows >= (1 << 48)):
                            raise ValueError("Raw row index cannot fit the provenance event ID")
                        event_ids[destination_rows] = (np.int64(info["period_id"]) << np.int64(48)) | rows
                        for level in LEVELS:
                            prefix = HDF_LEVEL[level]
                            events = reco_events if level == "sim" else handle["gen_event_features"][begin:end][local]
                            hadrons = handle[prefix + "_particle_features"][begin:end][local]
                            tokens, mask = make_particles(hadrons, events, info["period"])
                            counts = mask.sum(axis=1)
                            packed = np.ascontiguousarray(tokens[mask], dtype=np.float32)
                            packed.tofile(handles[level])
                            offsets[level][row_cursor + 1:row_cursor + count + 1] = cursors[level] + np.cumsum(counts)
                            cursors[level] += len(packed)
                            event_features[level][destination_rows] = events[:, :5]
                            values = compute_observables(hadrons, events[:, :5])
                            if set(values) != set(obs[level]):
                                raise ValueError("Observable schema differs from H1 physics definitions")
                            for name, array in values.items():
                                obs[level][name][destination_rows] = array
                        row_cursor += count
                        if row_cursor == count or right == len(selected_rows) or row_cursor % 250000 < count:
                            elapsed = time.monotonic() - started
                            print(json.dumps({"phase": "prepare_h1", "sample": sample, "rows": row_cursor,
                                              "total_rows": n_events, "seconds": elapsed,
                                              "particle_bytes": sum(cursors.values()) * 5 * 4}), flush=True)
                if path.stat().st_size != info["size_bytes"] or path.stat().st_mtime_ns != info["mtime_ns"]:
                    raise RuntimeError(f"Source file changed during preparation: {path}")
        finally:
            for handle in handles.values():
                handle.close()
        if row_cursor != n_events:
            raise RuntimeError("Prepared row count differs from selection plan")
        for array in list(offsets.values()) + list(event_features.values()) + [base_weights, event_ids, raw_rows, period_ids] + [a for group in obs.values() for a in group.values()]:
            array.flush()
        np.save(output / "split.npy", split)
        # Cache row IDs, rather than raw-file IDs, index exported weights.
        np.savez_compressed(output / "metadata.npz", split=split)
        manifest = {
            "schema_version": 1, "process": "h1_dis", "sample": sample,
            "generator": GENERATORS[sample], "periods": list(periods), "n_events": n_events,
            "provenance_kind": "test_fixture" if test_fixture else "shared_h1unfold_hdf",
            "full_dataset": max_events is None, "max_events": max_events,
            "selection": "pass_reco == 1 and pass_gen == 1",
            "selection_scope": "Conditional matched-selection benchmark; no acceptance/fake correction",
            "target_truth_use": "Supplied pass_gen flag used for benchmark acceptance; target truth features are evaluation-only",
            "source_files": [info for _, info, _ in plan],
            "source_code": "https://github.com/ViniciusMikuni/H1Unfold/blob/bca6d9ebf6191b5b7bfa9df36e4589d4f54173cb/scripts/prepare_data.py",
            "seed": seed, "train_fraction": train_fraction, "val_fraction": val_fraction,
            "split_counts": {name: int((split == code).sum()) for name, code in SPLITS.items()},
            "split_sha256": _digest(split), "event_ids_sha256": _digest(event_ids),
            "base_weights_sha256": _digest(base_weights),
            "base_weight_sum": float(base_weights.sum()), "base_weight_mean": float(base_weights.mean()),
            "particle_features": list(PARTICLE_FEATURES), "global_features": ["Q2", "y", "electron_px", "electron_py", "electron_pz"],
            "global_features_used_by_pfn": False, "particle_format": "ragged_float32_binary_with_int64_offsets",
            "full_particle_counts": cursors, "observable_names": {level: list(names) for level, names in OBSERVABLE_NAMES_BY_LEVEL.items()},
            "event_id_definition": "(period_id << 48) | raw_row; period_id Eminus06=0, Eplus0607=1; unique within each generator",
            "seconds": time.monotonic() - started,
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(output, destination)
    return destination


class H1Dataset:
    def __init__(self, cache_dir, sample="source", split="train", level="sim",
                 max_particles=None, allow_target_truth=False, limit=None):
        sample = SAMPLE_ALIASES.get(sample, sample)
        if sample not in SAMPLES or level not in LEVELS or split not in (*SPLITS, "all"):
            raise ValueError("Unknown H1 sample, level or split")
        if sample == "target" and level == "gen" and not allow_target_truth:
            raise PermissionError("Target generator features are blind truth; allow_target_truth=True only for evaluation")
        if max_particles not in (None, 0):
            raise ValueError("This full-event H1 benchmark retains every hadron and the lepton; constituent caps are disabled")
        self.sample, self.split, self.level = sample, split, level
        self.cache_dir = Path(cache_dir)
        base = self.root = self.cache_dir / sample
        self.manifest = json.loads((base / "manifest.json").read_text())
        if self.manifest.get("process") != "h1_dis" or self.manifest.get("schema_version") != 1:
            raise ValueError("Unsupported H1 cache")
        splits = np.load(base / "split.npy", mmap_mode="r", allow_pickle=False)
        self.indices = np.arange(len(splits), dtype=np.int64) if split == "all" else np.flatnonzero(splits == SPLITS[split])
        if limit is not None:
            if limit <= 0:
                raise ValueError("Dataset limit must be positive")
            self.indices = self.indices[:limit]
        self.event_index = np.arange(len(splits), dtype=np.int64)
        self.offsets = np.load(base / f"{level}_offsets.npy", mmap_mode="r", allow_pickle=False)
        self.particles = np.memmap(base / f"{level}_particles.bin", mode="r", dtype=np.float32,
                                   shape=(int(self.offsets[-1]), 5))
        self.event_features = np.load(base / f"{level}_event_features.npy", mmap_mode="r", allow_pickle=False)
        self.base_weights = np.load(base / "base_weights.npy", mmap_mode="r", allow_pickle=False)
        self.nominal_weights = self.base_weights
        self.event_ids = np.load(base / "event_ids.npy", mmap_mode="r", allow_pickle=False)
        self.raw_rows = np.load(base / "raw_rows.npy", mmap_mode="r", allow_pickle=False)
        self.period_ids = np.load(base / "period_ids.npy", mmap_mode="r", allow_pickle=False)
        self.observable_names = OBSERVABLE_NAMES_BY_LEVEL[level]
        self.observables = {name: np.load(base / f"{level}_obs_{name}.npy", mmap_mode="r", allow_pickle=False)
                            for name in self.observable_names}
        self.max_particles = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        import torch
        row = int(self.indices[position])
        first, last = self.offsets[row:row + 2]
        particles = np.array(self.particles[first:last], copy=True)
        index = torch.tensor(row, dtype=torch.long)
        return {"particles": torch.from_numpy(particles), "mask": torch.ones(len(particles), dtype=torch.bool),
                "global": torch.from_numpy(np.array(self.event_features[row], copy=True)),
                "index": index, "event_index": index,
                "nominal_weight": torch.tensor(float(self.base_weights[row]), dtype=torch.float64)}


class PairedH1Dataset:
    def __init__(self, cache_dir, sample="source", split="train", max_particles=None,
                 allow_target_truth=False, limit=None):
        self.gen = H1Dataset(cache_dir, sample, split, "gen", max_particles, allow_target_truth, limit)
        self.sim = H1Dataset(cache_dir, sample, split, "sim", max_particles, allow_target_truth, limit)
        if not np.array_equal(self.gen.indices, self.sim.indices):
            raise ValueError("H1 truth/reco split mismatch")
        self.indices, self.event_ids = self.gen.indices, self.gen.event_ids
        self.base_weights = self.gen.base_weights
        self.nominal_weights = self.base_weights
        self.sample, self.split = self.gen.sample, split

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        gen, sim = self.gen[position], self.sim[position]
        return {"gen": gen, "sim": sim, "index": gen["index"], "event_index": gen["event_index"],
                "nominal_weight": gen["nominal_weight"]}


def event_collate(batch):
    import torch
    if not batch:
        raise ValueError("Cannot collate an empty H1 batch")
    count = max(len(row["particles"]) for row in batch)
    particles = torch.zeros((len(batch), count, 5), dtype=torch.float32)
    mask = torch.zeros((len(batch), count), dtype=torch.bool)
    for i, row in enumerate(batch):
        n = len(row["particles"])
        particles[i, :n], mask[i, :n] = row["particles"], row["mask"]
    result = {"particles": particles, "mask": mask}
    for key in batch[0]:
        if key in result:
            continue
        result[key] = ({name: torch.stack([row[key][name] for row in batch]) for name in batch[0][key]}
                       if key == "observables" else torch.stack([row[key] for row in batch]))
    return result


def paired_collate(batch):
    import torch
    return {"gen": event_collate([row["gen"] for row in batch]),
            "sim": event_collate([row["sim"] for row in batch]),
            **{key: torch.stack([row[key] for row in batch]) for key in ("index", "event_index", "nominal_weight")}}


JetDataset = H1Dataset
PairedJetDataset = PairedH1Dataset
jet_collate = event_collate


def validate_cache(cache_dir, production=True, verify_raw=False):
    manifests = {}
    for sample in SAMPLES:
        base = Path(cache_dir) / sample
        m = json.loads((base / "manifest.json").read_text())
        if m.get("process") != "h1_dis" or m.get("sample") != sample or m.get("schema_version") != 1:
            raise ValueError("Invalid H1 cache manifest")
        if production and (m["provenance_kind"] != "shared_h1unfold_hdf" or not m["full_dataset"]):
            raise ValueError("Production requires all selected events from real H1 files, not fixtures or capped caches")
        if m["selection"] != "pass_reco == 1 and pass_gen == 1":
            raise ValueError("Only the matched-selection benchmark is implemented")
        for source in m["source_files"] if verify_raw else ():
            stat = Path(source["path"]).stat()
            if stat.st_size != source["size_bytes"] or stat.st_mtime_ns != source["mtime_ns"]:
                raise ValueError("Raw H1 source file changed since preprocessing")
        splits = np.load(base / "split.npy", mmap_mode="r", allow_pickle=False)
        ids = np.load(base / "event_ids.npy", mmap_mode="r", allow_pickle=False)
        weights = np.load(base / "base_weights.npy", mmap_mode="r", allow_pickle=False)
        n = m["n_events"]
        if splits.shape != (n,) or ids.shape != (n,) or weights.shape != (n,):
            raise ValueError("Incorrect H1 cache metadata lengths")
        if _digest(splits) != m["split_sha256"] or _digest(ids) != m["event_ids_sha256"] or _digest(weights) != m["base_weights_sha256"]:
            raise ValueError("H1 row IDs, split or nominal weights changed")
        if np.any(np.diff(ids) <= 0) or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("Invalid H1 row identities or weights")
        if m["split_counts"] != {name: int((splits == code).sum()) for name, code in SPLITS.items()}:
            raise ValueError("H1 split counts changed")
        with np.load(base / "metadata.npz", allow_pickle=False) as metadata:
            if not np.array_equal(metadata["split"], splits):
                raise ValueError("Export split metadata changed")
        for level in LEVELS:
            offsets = np.load(base / f"{level}_offsets.npy", mmap_mode="r", allow_pickle=False)
            if offsets.shape != (n + 1,) or offsets[0] != 0 or np.any(np.diff(offsets) <= 0):
                raise ValueError("Invalid H1 particle offsets")
            if (base / f"{level}_particles.bin").stat().st_size != int(offsets[-1]) * 5 * 4:
                raise ValueError("Incomplete H1 particle payload")
            for name in OBSERVABLE_NAMES_BY_LEVEL[level]:
                if np.load(base / f"{level}_obs_{name}.npy", mmap_mode="r", allow_pickle=False).shape != (n,):
                    raise ValueError("Invalid H1 observable length")
        manifests[sample] = m
    for key in ("periods", "seed", "train_fraction", "val_fraction", "selection"):
        if manifests["source"][key] != manifests["target"][key]:
            raise ValueError(f"Source/target mismatch: {key}")
    return manifests


def write_cache_manifest(cache_dir):
    manifests = validate_cache(cache_dir, production=False)
    root = Path(cache_dir)
    result = {"schema_version": 1, "process": "h1_dis",
              "samples": {name: {"path": f"{name}/manifest.json",
                                 "manifest_sha256": hashlib.sha256((root / name / "manifest.json").read_bytes()).hexdigest()}
                          for name in SAMPLES},
              "periods": manifests["source"]["periods"],
              "seed": manifests["source"]["seed"],
              "train_fraction": manifests["source"]["train_fraction"],
              "val_fraction": manifests["source"]["val_fraction"],
              "selection": "both",
              "full_dataset": all(m["full_dataset"] for m in manifests.values())}
    (root / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
