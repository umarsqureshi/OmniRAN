from pathlib import Path
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from omniran.metrics import (add_ratios, closure_metrics, ensemble_curve, histogram_probabilities,
                             normalize_weights, vlc_divergence, weighted_wasserstein)
from omniran.observables import figure_groups, observable_values, paper_spec
from omniran.reporting import aligned_weights, compile_document, compute_report, metric_table, row_scale


def test_flow_probabilities_include_whole_sample():
    values = [-np.inf, -1., 0., 1., 2., 3., np.inf, np.nan]
    p = histogram_probabilities(values, [0., 1., 2.], np.ones(8), infinities_as_flow=True)
    np.testing.assert_allclose(p, np.array([1, 2, 2, 2, 1]) / 8)
    undefined_inf = histogram_probabilities(values, [0., 1., 2.], np.ones(8))
    np.testing.assert_allclose(undefined_inf, np.array([1, 2, 1, 1, 3]) / 8)
    assert vlc_divergence(p, p) == 0
    assert vlc_divergence([1., 0.], [0., 1.]) == 1


def test_unbinned_w1_includes_tails_but_conditions_on_finite_values():
    assert weighted_wasserstein([0., 100., -np.inf], [1., 101.], [1., 1., 8.], [1., 1.]) == 1
    row = closure_metrics([0., 100.], [0., 200.], [-1., 1.], [1., 1.], [1., 1.])
    assert row["vlc"] == 0
    assert row["w1"] == 50


def test_shared_event_covariance_matches_influence_function():
    values = np.array([0., 1., 2., 7., np.nan])
    edges = np.array([-.5, 1.5, 2.5])
    weights = np.array([[1., 2., 3., 4., 2.], [3., 1., 2., 1., 1.]])
    weights = np.stack([normalize_weights(w) for w in weights])
    indicator = np.array([[1, 1, 0, 0, 0], [0, 0, 1, 0, 0]])
    probability = weights @ indicator.T
    influence = np.mean(weights[:, None, :] * (indicator[None, :, :] - probability[:, :, None]), axis=0)
    result = ensemble_curve(values, edges, weights)
    np.testing.assert_allclose(result["mc_error"], np.sqrt(np.sum(influence ** 2, axis=1)) / np.diff(edges))
    np.testing.assert_allclose(result["run_sd"], probability.std(axis=0, ddof=1) / np.diff(edges), atol=1e-15)
    single = ensemble_curve(values, edges, weights[:1])
    duplicated = ensemble_curve(values, edges, np.repeat(weights[:1], 4, axis=0))
    np.testing.assert_allclose(single["mc_error"], duplicated["mc_error"])
    np.testing.assert_allclose(duplicated["run_sd"], 0)


def test_ratio_error_counts_target_once_and_omits_empty_bins():
    target = dict(density=np.array([2., 0.]), mc_error=np.array([.3, 0.]), error=np.array([.3, 0.]))
    source = dict(density=np.array([3., 1.]), mc_error=np.array([.1, .1]), error=np.array([.2, .1]))
    curves = add_ratios(dict(target=target, prior=source))
    np.testing.assert_allclose(curves["prior"]["ratio"], [1.5, 0.])
    np.testing.assert_allclose(curves["prior"]["ratio_error"], [np.hypot(.2 / 2, 3 * .3 / 4), 0])
    assert curves["prior"]["ratio_defined"].tolist() == [True, False]
    assert not np.any(curves["target"]["ratio_error"])


def test_weight_alignment_rejects_partial_or_duplicate_events(tmp_path):
    path = tmp_path / "weights.npz"
    np.savez(path, event_index=[9, 4, 7], weights=[3., 1., 2.])
    np.testing.assert_array_equal(aligned_weights(path, [4, 7, 9]), [1., 2., 3.])
    with pytest.raises(ValueError, match="complete held-out"):
        aligned_weights(path, [4, 7])
    np.savez(path, event_index=[4, 4, 9], weights=[1., 2., 3.])
    with pytest.raises(ValueError, match="unique"):
        aligned_weights(path, [4, 7, 9])


def test_only_manuscript_observables_are_exported():
    for experiment, size, panels in (("leading_jet", 15, 30), ("yukawa", 21, 21), ("h1", 12, 24)):
        spec = paper_spec(experiment)
        assert len(spec["observables"]) == size
        groups = figure_groups(experiment)
        assert sum(len(group) for _, group in groups) == panels
        assert all(len(group) <= 6 for _, group in groups)
        if experiment == "yukawa":
            assert all(level == "truth" for _, group in groups for level, _ in group)
    assert [item["name"] for item in paper_spec("h1")["observables"]][:3] == ["hfs_px", "hfs_py", "hfs_pz"]


def test_ln_rho_preserves_original_nonpositive_mass_convention():
    spec = paper_spec("leading_jet")
    values = {item["name"]: np.ones(4) for item in spec["observables"] if item["name"] != "ln_rho"}
    values["softdrop_mass"] = np.array([0., -1e-4, 2., np.nan])
    values["jet_pt"] = np.array([1., 1., 4., 1.])
    dataset = SimpleNamespace(indices=np.arange(4), observables=values)
    result = observable_values(dataset, "leading_jet")
    assert np.all(np.isneginf(result["ln_rho"][:2]))
    assert result["ln_rho"][2] == pytest.approx(np.log(.25))
    assert np.isnan(result["ln_rho"][3])
    assert result["softdrop_mass"][1] == 0


def _fixture_backend(experiment):
    spec = paper_spec(experiment)
    values = {item["name"]: np.linspace(spec["bin_edges"]["truth"][item["name"]][0],
                                      spec["bin_edges"]["truth"][item["name"]][-1], 6)
              for item in spec["observables"]}
    def factory(cache, sample, split, level, **kwargs):
        assert split == "test"
        if sample == "target" and level == "gen":
            assert kwargs["allow_target_truth"]
        return SimpleNamespace(indices=np.array([1, 3, 5]), event_index=np.arange(6),
                               nominal_weights=np.array([1., 1., 1., 2., 1., 3.]), observables=values)
    return SimpleNamespace(JetDataset=factory)


def test_h1_report_uses_nominal_weights_and_never_drops_seeds(tmp_path, monkeypatch):
    import omniran.data
    monkeypatch.setattr(omniran.data, "get_backend", lambda _: _fixture_backend("h1"))
    run = tmp_path / "omniran" / "seed_17"
    run.mkdir(parents=True)
    np.savez(run / "weights.npz", event_index=[5, 1, 3], weights=[1., 1., 1.])
    (run / "training_summary.json").write_text(json.dumps(dict(status="complete", test_events=3,
        config=dict(experiment="h1", method="omniran", seed=17))))
    result = compute_report("h1", "unused", tmp_path, [17], ["omniran"])
    assert len(result["metrics"]) == 12
    for name, rows in result["metrics"].items():
        assert rows["omniran"]["vlc"]["mean"] == pytest.approx(0.)
        assert rows["omniran"]["w1"]["mean"] == pytest.approx(0.)
        np.testing.assert_allclose(result["histograms"]["truth"][name]["curves"]["prior"]["density"],
                                   result["histograms"]["truth"][name]["curves"]["omniran"]["density"])
    assert len(result["timing_missing"]) == 1
    with pytest.raises(FileNotFoundError, match="no seeds are dropped"):
        compute_report("h1", "unused", tmp_path, [17, 23], ["omniran"])
    with pytest.raises(ValueError, match="excludes Aussie"):
        compute_report("h1", "unused", tmp_path, [17], ["aussie"])


def _table_fixture():
    spec = paper_spec("h1")
    metrics = {item["name"]: {method: {metric: dict(mean=value, std=value / 10, n_seeds=1)
               for metric in ("vlc", "w1")} for method, value in
               (("prior", .003), ("omniran", .001), ("omnifold", .002))}
               for item in spec["observables"]}
    return dict(experiment="h1", methods=["omniran", "omnifold"], spec=spec, metrics=metrics)


def test_table_ranking_scales_and_no_detector_tables():
    result = _table_fixture()
    text = metric_table(result, "vlc")
    assert r"\textbf{\textsc{OmniRAN}}" in text
    assert r"\boldsymbol{0.100}" in text
    assert r"\mathit{0.200}" in text
    assert "Detector" not in text
    assert "Aussie" not in text
    assert row_scale({"prior": dict(mean=1e-5, std=0), "omniran": dict(mean=1e-6, std=1e-9)}) <= -7


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="TeX Live is not installed")
def test_tables_compile_in_standalone_latex_document(tmp_path):
    compile_document(tmp_path, [], _table_fixture())
    assert (tmp_path / "comparison.pdf").stat().st_size > 1000
    assert "Fatal error" not in (tmp_path / "latex_build.log").read_text()


def test_plot_style_and_ratio_geometry(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from omniran.plotting import COLORS, draw_panel, panel_axes, plot_settings
    values = np.array([.1, .2, .7, .8])
    edges = np.array([0., .5, 1.])
    curves = {name: ensemble_curve(values, edges, [np.ones(4)]) for name in ("target", "prior", "omniran")}
    table = dict(edges=edges, curves=add_ratios(curves))
    with plt.rc_context(plot_settings(False)):
        figure = plt.figure(figsize=(9, 9))
        top, ratio = panel_axes(figure)
        legend = draw_panel(top, ratio, table, dict(label="Jet Mass", log_y=False), "truth", usetex=False)
        assert top.yaxis.label.get_fontsize() == 26
        assert ratio.yaxis.label.get_text() == "Ratio"
        assert ratio.get_ylim() == (.8, 1.2)
        assert legend.get_frame().get_alpha() == .5
        assert all(text.get_fontsize() == 22 for text in legend.get_texts())
        assert top.get_gridspec().get_height_ratios() == [3, 1]
        assert COLORS == dict(target="C0", prior="C7", omniran="C3", omnifold="C2", aussie="C1")
        figure.savefig(tmp_path / "plot.pdf", bbox_inches="tight")
        plt.close(figure)
    assert (tmp_path / "plot.pdf").stat().st_size > 1000


@pytest.mark.parametrize("metadata,match", [
    ({"status": "running"}, "not complete"),
    ({"status": "complete", "config": {"experiment": "yukawa"}}, "experiment"),
    ({"status": "complete", "config": {"method": "omnifold"}}, "method"),
    ({"status": "complete", "config": {"seed": 23}}, "seed"),
    ({}, "No completed training result"),
])
def test_incomplete_or_mismatched_run_rejected_before_loading_truth(tmp_path, monkeypatch, metadata, match):
    import omniran.data
    def forbidden_backend(_):
        pytest.fail("Dataset access happened before cohort authentication")
    monkeypatch.setattr(omniran.data, "get_backend", forbidden_backend)
    run = tmp_path / "omniran" / "seed_17"
    run.mkdir(parents=True)
    np.savez(run / "weights.npz", event_index=[1, 3, 5], weights=[1., 1., 1.])
    (run / "training_summary.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=match):
        compute_report("h1", "unused", tmp_path, [17], ["omniran"])


def test_status_and_saved_checksum_must_agree_with_final_summary(tmp_path):
    from omniran.reporting import _preflight_runs
    run = tmp_path / "omniran" / "seed_17"
    run.mkdir(parents=True)
    np.savez(run / "weights.npz", event_index=[1], weights=[1.])
    (run / "training_summary.json").write_text(json.dumps(dict(status="complete")))
    (run / "status.json").write_text(json.dumps(dict(status="checkpointed")))
    with pytest.raises(ValueError, match="not complete"):
        _preflight_runs("h1", tmp_path, [17], ["omniran"])
    (run / "status.json").write_text(json.dumps(dict(status="complete", weights_sha256="incorrect")))
    with pytest.raises(ValueError, match="checksum"):
        _preflight_runs("h1", tmp_path, [17], ["omniran"])
    (run / "status.json").unlink()
    (run / "training_summary.json").write_text(json.dumps(dict(method="base_ran_pfn", seed=17,
                                                test_n_sim=1, weights_npz="weights.npz")))
    assert _preflight_runs("h1", tmp_path, [17], ["omniran"])["omniran", 17]["digest"]


def test_report_replaces_managed_outputs_and_removes_stale_pdf_and_timing(tmp_path, monkeypatch):
    import omniran.reporting as reporting
    result = _table_fixture()
    result.update(seeds=[17], histograms={}, timing={}, timing_missing=[dict(method="omniran", seed=17)])
    monkeypatch.setattr(reporting, "compute_report", lambda *args: result)
    def figures(experiment, tables, spec, directory, **kwargs):
        directory.mkdir(parents=True)
        (directory / "current.pdf").write_bytes(b"current plot")
        return []
    monkeypatch.setattr(reporting, "draw_figures", figures)
    output = tmp_path / "comparison"
    (output / "figures").mkdir(parents=True)
    (output / "figures" / "stale.pdf").write_bytes(b"stale")
    for name in ("comparison.pdf", "wall_time.json", "latex_build.log"):
        (output / name).write_text("stale")
    (output / "user_notes.txt").write_text("retain")
    manifest = reporting.report("h1", "unused", "unused", [17], output_dir=output, compile_pdf=False)
    assert manifest["report_pdf"] is None
    assert manifest["timing"] == {}
    assert (output / "figures" / "current.pdf").exists()
    assert not (output / "figures" / "stale.pdf").exists()
    for name in ("comparison.pdf", "wall_time.json", "latex_build.log"):
        assert not (output / name).exists()
    assert (output / "user_notes.txt").read_text() == "retain"
    assert json.loads((output / "report_manifest.json").read_text())["status"] == "complete"


def test_timing_matches_paper_titles_fonts_and_symmetric_h1_spacing(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from omniran.plotting import draw_timing
    close_figure = plt.close
    monkeypatch.setattr(plt, "close", lambda figure: None)
    timing = {"omnifold": dict(mean=10800., std=1000.), "omniran": dict(mean=7200., std=800.)}
    draw_timing(timing, tmp_path / "timing.pdf", experiment="h1", usetex=False)
    figure = plt.gcf()
    axis = figure.axes[0]
    assert axis.get_title() == "H1 Deep Inelastic Scattering"
    assert axis.title.get_fontsize() == 30
    assert axis.yaxis.label.get_fontsize() == 28
    assert all(label.get_fontsize() == 28 for label in axis.get_xticklabels())
    assert [label.get_text() for label in axis.get_xticklabels()] == ["OmniRAN", "OmniFold"]
    np.testing.assert_allclose(axis.get_xticks(), [.5, 1.5])
    np.testing.assert_allclose(axis.get_xlim(), [-.4025, 2.4025])
    np.testing.assert_allclose(figure.get_size_inches(), [9., 9.])
    assert (tmp_path / "timing.pdf").stat().st_size > 1000
    close_figure(figure)
