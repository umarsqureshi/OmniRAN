"""Small raw-format fixtures exercise preparation without downloading datasets."""
from pathlib import Path

import numpy as np
import pytest

from omniran.data import get_backend, prepare


def make_raw_files(experiment, root, n_events=40):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(63)
    if experiment == "leading_jet":
        for sample in ("Pythia26", "Herwig"):
            payload = {}
            for level in ("gen", "sim"):
                particles = np.zeros((n_events, 4, 4), dtype=np.float32)
                particles[:, :3, 0] = rng.uniform(.1, 1., (n_events, 3))
                particles[:, :3, 1:3] = rng.normal(0, .1, (n_events, 3, 2))
                particles[:, :3, 3] = np.array([0., .1, .3])
                jets = np.column_stack((rng.uniform(220, 300, n_events),
                                        rng.normal(0, 1, n_events),
                                        rng.uniform(-np.pi, np.pi, n_events),
                                        rng.uniform(5, 35, n_events))).astype(np.float32)
                payload[f"{level}_particles"] = particles
                payload[f"{level}_jets"] = jets
                payload[f"{level}_mults"] = np.full(n_events, 3)
                for name in ("lhas", "widths", "ang2s", "tau2s", "sdms", "zgs"):
                    payload[f"{level}_{name}"] = rng.uniform(.05, .2, n_events)
            np.savez(root / f"{sample}_Zjet_pTZ-200GeV_0.npz", **payload)
    elif experiment == "yukawa":
        import pandas as pd
        backend = get_backend(experiment)
        for sample in backend.SAMPLES:
            momentum = rng.normal(0, 50., (n_events, 16, 4))
            momentum[..., 0] = np.sqrt(np.square(momentum[..., 1:]).sum(-1) + 25.**2)
            angles = np.where(np.arange(n_events) % 2, 90., 45.)
            rows = np.column_stack((angles, momentum.reshape(n_events, -1)))
            pd.DataFrame(rows).to_hdf(root / backend.FILENAMES[sample], key="events", format="table")
    elif experiment == "h1":
        import h5py
        for sample in ("Rapgap", "Djangoh"):
            with h5py.File(root / f"{sample}_Eminus06.h5", "w") as handle:
                for prefix in ("gen", "reco"):
                    particles = np.zeros((n_events, 4, 4), dtype=np.float32)
                    particles[:, :3, 0] = rng.uniform(1, 10, (n_events, 3))
                    particles[:, :3, 1] = rng.uniform(-1, 2, (n_events, 3))
                    particles[:, :3, 2] = rng.uniform(-np.pi, np.pi, (n_events, 3))
                    particles[:, :3, 3] = [0, 1, -1]
                    events = np.column_stack((rng.uniform(180, 800, n_events),
                                              rng.uniform(.2, .7, n_events),
                                              rng.uniform(8, 20, n_events),
                                              rng.uniform(2, 6, n_events),
                                              rng.uniform(-20, -5, n_events)))
                    if prefix == "reco":
                        events = np.column_stack((events, rng.uniform(.1, 3., n_events)))
                    events = np.column_stack((events, np.ones(n_events)))
                    events[-1, -1] = 0
                    handle[f"{prefix}_particle_features"] = particles
                    handle[f"{prefix}_event_features"] = events
    else:
        raise ValueError(experiment)
    return root


def make_cache(root, experiment, n_events=40):
    root = Path(root)
    raw = make_raw_files(experiment, root / "raw", n_events)
    cache = root / "cache"
    options = {} if experiment == "leading_jet" else {"test_fixture": True}
    prepare(experiment, raw, cache, **options)
    return cache


@pytest.mark.parametrize("experiment", ["leading_jet", "yukawa", "h1"])
def test_preparation_preserves_pairing_and_truth_gate(tmp_path, experiment):
    backend = get_backend(experiment)
    cache = make_cache(tmp_path, experiment)
    pair = backend.PairedJetDataset(cache, "source", "train")
    assert np.array_equal(pair.gen.indices, pair.sim.indices)
    assert np.all(pair.gen.nominal_weights > 0)
    assert np.array_equal(pair.gen.event_index[pair.indices], pair.indices)
    batch = backend.paired_collate([pair[0], pair[1]])
    assert batch["gen"]["particles"].shape[0] == 2
    assert batch["sim"]["mask"].dtype.is_floating_point is False
    with pytest.raises(PermissionError):
        backend.JetDataset(cache, "target", level="gen")
    truth = backend.JetDataset(cache, "target", "test", "gen", allow_target_truth=True)
    assert len(truth) > 0
    manifests = backend.validate_cache(cache, production=False)
    for sample, manifest in manifests.items():
        expected = np.empty(manifest["n_events"], dtype=np.uint8)
        order = np.random.default_rng(12345 + sum(sample.encode("ascii"))).permutation(len(expected))
        a, b = round(.75 * len(expected)), round(.10 * len(expected))
        expected[order[:a]], expected[order[a:a + b]], expected[order[a + b:]] = 0, 1, 2
        with np.load(cache / sample / "metadata.npz") as meta:
            assert np.array_equal(expected, meta["split"])


def test_photon_pid_zero_is_not_padding(tmp_path):
    cache = make_cache(tmp_path, "leading_jet")
    data = get_backend("leading_jet").JetDataset(cache, split="all", level="gen")
    first = data[0]
    assert first["mask"].sum().item() == 3
    assert (first["particles"][:, 3] == 0).sum().item() == 1
    assert data.observables["photon_pt_fraction"][0] > 0
    assert np.allclose(data.particles[data.offsets[0]:data.offsets[1], 0],
                       np.sort(data.particles[data.offsets[0]:data.offsets[1], 0])[::-1])


def test_yukawa_angle_selection_and_reco_slots(tmp_path):
    cache = make_cache(tmp_path, "yukawa")
    backend = get_backend("yukawa")
    source = backend.JetDataset(cache, "source", "all", "gen")
    target = backend.JetDataset(cache, "target", "all", "sim")
    assert len(source) == 40 and len(target) == 20
    assert np.array_equal(target.event_ids, np.arange(0, 40, 2))
    assert source[0]["particles"].shape == (3, 5)
    assert target[0]["particles"].shape == (8, 5)
    assert np.all(np.load(cache / "target" / "angles.npy") == 45.)


def test_h1_nominal_weights_and_electron(tmp_path):
    cache = make_cache(tmp_path, "h1")
    backend = get_backend("h1")
    pair = backend.PairedJetDataset(cache, "source", "all")
    assert len(pair) == 39
    assert not np.allclose(pair.nominal_weights, 1)
    batch = backend.paired_collate([pair[0], pair[1]])
    assert np.allclose(batch["nominal_weight"], pair.nominal_weights[:2])
    for level in ("gen", "sim"):
        particles = batch[level]["particles"]
        assert np.all(particles[:, -1, 3].numpy() == -1)
        assert np.all(particles[:, -1, 4].numpy() == 1)
        assert np.all(particles[:, :-1, 4].numpy() == 0)
        assert batch[level]["mask"].sum().item() == 8
    with pytest.raises(ValueError, match="fixtures"):
        backend.validate_cache(cache, production=True)


def test_paper_preflight_rejects_incomplete_real_format_cache(tmp_path):
    from omniran.data import validate_paper_cache
    cache = make_cache(tmp_path, "leading_jet")
    with pytest.raises(ValueError, match="requires all"):
        validate_paper_cache("leading_jet", cache)


def _paper_preflight_manifest(experiment, sample):
    from omniran.data import _PAPER_EVENT_COUNTS
    n = _PAPER_EVENT_COUNTS[experiment][sample]
    result = {"n_events": n, "seed": 12345, "train_fraction": .75,
              "val_fraction": .10, "full_dataset": True, "max_events": None}
    if experiment == "leading_jet":
        result["source_files"] = [
            {"name": f"{sample}_Zjet_pTZ-200GeV_{i}.npz",
             "rows_used": min(100_000, n - i * 100_000)} for i in range(17)]
    elif experiment == "yukawa":
        result.update(max_reco_objects=8, source_angle_selection="all" if sample == "source" else "exact_equality",
                      data_angle_degrees=None if sample == "source" else 45.)
    else:
        result.update(periods=["Eminus06"], selection="pass_reco == 1 and pass_gen == 1")
    return result


def _mock_paper_backend(monkeypatch, experiment, sample, manifest):
    from types import SimpleNamespace
    import omniran.data as data
    calls = []

    def validate(cache_dir, production):
        calls.append(production)
        return {sample: manifest}

    monkeypatch.setattr(data, "get_backend", lambda _: SimpleNamespace(validate_cache=validate))
    return calls


@pytest.mark.parametrize("experiment,sample,key,value,match", [
    ("leading_jet", "Pythia26", "seed", 17, "seed=12345"),
    ("leading_jet", "Pythia26", "train_fraction", .7, "train_fraction=0.75"),
    ("leading_jet", "Pythia26", "val_fraction", .15, "val_fraction=0.1"),
    ("leading_jet", "Pythia26", "full_dataset", False, "capped"),
    ("leading_jet", "Pythia26", "max_events", 150000, "capped"),
    ("leading_jet", "Pythia26", "source_files", [], "17 complete"),
    ("yukawa", "target", "data_angle_degrees", 90., "45 degrees"),
    ("yukawa", "source", "source_angle_selection", "45", "all CP angles"),
    ("yukawa", "source", "max_reco_objects", 13, "eight"),
    ("h1", "source", "periods", ["Eplus0607"], "matched Eminus06"),
    ("h1", "source", "selection", "pass_reco == 1", "matched Eminus06"),
])
def test_paper_preflight_rejects_recipe_changes(tmp_path, monkeypatch, experiment, sample,
                                               key, value, match):
    from omniran.data import validate_paper_cache
    manifest = _paper_preflight_manifest(experiment, sample)
    manifest[key] = value
    calls = _mock_paper_backend(monkeypatch, experiment, sample, manifest)
    with pytest.raises(ValueError, match=match):
        validate_paper_cache(experiment, tmp_path)
    assert calls == [True]


def test_paper_preflight_accepts_legacy_full_cache_and_checks_actual_split(tmp_path, monkeypatch):
    from omniran.data import validate_paper_cache
    sample = "Pythia26"
    manifest = _paper_preflight_manifest("leading_jet", sample)
    del manifest["full_dataset"]
    del manifest["max_events"]
    calls = _mock_paper_backend(monkeypatch, "leading_jet", sample, manifest)
    n = manifest["n_events"]
    order = np.random.default_rng(12345 + sum(sample.encode("ascii"))).permutation(n)
    a, b = round(.75 * n), round(.10 * n)
    split = np.empty(n, dtype=np.uint8)
    split[order[:a]], split[order[a:a + b]], split[order[a + b:]] = 0, 1, 2
    root = tmp_path / sample
    root.mkdir()
    np.savez_compressed(root / "metadata.npz", split=split)
    assert validate_paper_cache("leading_jet", tmp_path)[sample] == manifest
    split[order[0]], split[order[-1]] = 2, 0
    np.savez_compressed(root / "metadata.npz", split=split)
    with pytest.raises(ValueError, match="deterministic split"):
        validate_paper_cache("leading_jet", tmp_path)
    assert calls == [True, True]
