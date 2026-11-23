"""Reproduce the manuscript's closure figures and distance tables."""
from __future__ import annotations

import csv
import hashlib
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from .metrics import add_ratios, closure_metrics, ensemble_curve, normalize_weights, summarize
from .observables import METHODS, METHOD_LABELS, observable_values, paper_spec
from .plotting import draw_figures, draw_timing


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path, value):
    Path(path).write_text(json.dumps(_jsonable(value), indent=2, allow_nan=False) + "\n")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aligned_weights(path, expected_ids):
    expected_ids = np.asarray(expected_ids, dtype=np.int64)
    with np.load(path, allow_pickle=False) as archive:
        ids = np.asarray(archive["event_index"])
        weights = np.asarray(archive["weights"], dtype=float)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"Invalid event IDs in {path}")
    if weights.shape != ids.shape or len(np.unique(ids)) != len(ids):
        raise ValueError(f"Weights and unique event IDs must align: {path}")
    order, expected_order = np.argsort(ids), np.argsort(expected_ids)
    if not np.array_equal(ids[order], expected_ids[expected_order]):
        raise ValueError(f"Weights do not cover the complete held-out source test sample: {path}")
    normalize_weights(weights)
    result = np.empty_like(weights)
    result[expected_order] = weights[order]
    return result


def _dataset_view(dataset, experiment):
    indices = np.asarray(dataset.indices, dtype=np.int64)
    ids = np.asarray(dataset.event_index, dtype=np.int64)[indices]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("The test dataset contains duplicate event IDs")
    nominal = normalize_weights(np.asarray(dataset.nominal_weights, dtype=float)[indices])
    return dict(ids=ids, nominal=nominal, values=observable_values(dataset, experiment))


def _cohort(experiment, seeds, methods):
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Provide distinct nonnegative training seeds")
    methods = tuple(methods) if methods is not None else tuple(m for m in METHODS if experiment != "h1" or m != "aussie")
    if not methods or len(set(methods)) != len(methods) or any(m not in METHODS for m in methods):
        raise ValueError("Provide distinct methods from omniran, omnifold, and aussie")
    if experiment == "h1" and "aussie" in methods:
        raise ValueError("The H1 paper comparison excludes Aussie")
    return seeds, methods


def _preflight_runs(experiment, runs_dir, seeds, methods):
    aliases = {"base_ran_pfn": "omniran", "omnifold_paper_pfn": "omnifold", "aussie_pfn": "aussie"}
    records = {}
    for method in methods:
        for seed in seeds:
            directory = Path(runs_dir) / method / f"seed_{seed}"
            weights_path, summary_path = directory / "weights.npz", directory / "training_summary.json"
            for path in (weights_path, summary_path):
                if not path.is_file():
                    raise FileNotFoundError(f"Missing requested completed run: {path}; no seeds are dropped automatically")
            summary = json.loads(summary_path.read_text())
            metadata = [(summary_path, summary)]
            for name in ("status.json", "completion.json", "config.json"):
                path = directory / name
                if path.exists():
                    metadata.append((path, json.loads(path.read_text())))
            completed = False
            for path, record in metadata:
                if path.name != "config.json" and "status" in record:
                    if record["status"] != "complete":
                        raise ValueError(f"Requested run is not complete: {path} ({record['status']})")
                    completed = True
                for identity in (record, record.get("config", {})):
                    for key, expected in (("experiment", experiment), ("method", method), ("seed", seed)):
                        actual = identity.get(key, expected)
                        if key == "method":
                            actual = aliases.get(actual, actual)
                        if actual != expected:
                            raise ValueError(f"Requested {key}={expected} disagrees with {path}: {actual}")
            legacy_final = ("status" not in summary and summary.get("test_n_sim", 0) > 0
                            and bool(summary.get("weights_npz")))
            if not completed and not legacy_final:
                raise ValueError(f"No completed training result in {summary_path}")
            digest = _sha(weights_path)
            for path, record in metadata:
                if record.get("weights_sha256", digest) != digest:
                    raise ValueError(f"Saved weights checksum disagrees with {path}")
            records[method, seed] = dict(path=weights_path, summary=summary, digest=digest,
                                        metadata_sha256={path.name: _sha(path) for path, _ in metadata})
    return records


def compute_report(experiment, cache_dir, runs_dir, seeds=(17, 23, 41, 59), methods=None):
    from .data import get_backend
    spec = paper_spec(experiment)
    seeds, methods = _cohort(experiment, seeds, methods)
    records = _preflight_runs(experiment, runs_dir, seeds, methods)
    backend = get_backend(experiment)
    source = _dataset_view(backend.JetDataset(cache_dir, "source", "test", "gen"), experiment)
    weights, runs, elapsed = {}, [], {method: [] for method in methods}
    timing_missing = []
    for method in methods:
        weights[method] = []
        for seed in seeds:
            record = records[method, seed]
            path, summary = record["path"], record["summary"]
            correction = normalize_weights(aligned_weights(path, source["ids"]))
            if _sha(path) != record["digest"]:
                raise ValueError(f"Weights changed during report preflight: {path}")
            for filename, digest in record["metadata_sha256"].items():
                if _sha(path.parent / filename) != digest:
                    raise ValueError(f"Run metadata changed during report preflight: {path.parent / filename}")
            for key in ("test_events", "test_n_sim"):
                if key in summary and summary[key] != len(source["ids"]):
                    raise ValueError(f"Reported test count disagrees with the cache: {path}")
            weights[method].append(normalize_weights(correction * source["nominal"]))
            runs.append(dict(method=method, seed=seed, weights=str(path.resolve()),
                             weights_sha256=record["digest"], metadata_sha256=record["metadata_sha256"]))
            seconds = summary.get("elapsed_training_seconds")
            if seconds is None or not np.isfinite(seconds) or seconds <= 0:
                timing_missing.append(dict(method=method, seed=seed))
            else:
                elapsed[method].append(float(seconds))
        weights[method] = np.stack(weights[method])
    views = {}
    for level in spec["bin_edges"]:
        physical = "gen" if level == "truth" else "sim"
        views[level] = {}
        for sample in ("source", "target"):
            if level == "truth" and sample == "source":
                views[level][sample] = source
                continue
            dataset = backend.JetDataset(cache_dir, sample, "test", physical,
                                         allow_target_truth=sample == "target" and level == "truth")
            views[level][sample] = _dataset_view(dataset, experiment)
    target = views["truth"]["target"]
    for level in views:
        for sample, reference in (("source", source), ("target", target)):
            if not np.array_equal(views[level][sample]["ids"], reference["ids"]):
                raise ValueError("Detector and particle samples are not paired in the same order")
            if not np.array_equal(views[level][sample]["nominal"], reference["nominal"]):
                raise ValueError("Detector and particle nominal weights disagree")
    histograms, metrics = {}, {}
    for level, domains in views.items():
        histograms[level] = {}
        for item in spec["observables"]:
            name = item["name"]
            x, y = domains["source"]["values"][name], domains["target"]["values"][name]
            edges = np.asarray(spec["bin_edges"][level][name])
            curves = dict(target=ensemble_curve(y, edges, [target["nominal"]]),
                          prior=ensemble_curve(x, edges, [source["nominal"]]))
            curves.update({method: ensemble_curve(x, edges, weights[method]) for method in methods})
            histograms[level][name] = dict(edges=edges, curves=add_ratios(curves))
            if level == "truth":
                metrics[name] = {}
                for method in ("prior", *methods):
                    rows = [source["nominal"]] if method == "prior" else weights[method]
                    per_seed = [closure_metrics(x, y, edges, row, target["nominal"],
                                               infinities_as_flow=experiment == "leading_jet") for row in rows]
                    metrics[name][method] = {metric: summarize([row[metric] for row in per_seed])
                                              for metric in ("vlc", "w1")}
    timing = {method: summarize(elapsed[method]) for method in methods} if not timing_missing else {}
    return dict(experiment=experiment, seeds=list(seeds), methods=list(methods), spec=spec,
                histograms=histograms, metrics=metrics, timing=timing, timing_missing=timing_missing,
                runs=runs, n_source=len(source["ids"]), n_target=len(target["ids"]),
                source_event_sha256=hashlib.sha256(source["ids"].astype("<i8").tobytes()).hexdigest(),
                target_event_sha256=hashlib.sha256(target["ids"].astype("<i8").tobytes()).hexdigest())


def _fixed(value, places=3):
    return format(Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP), f".{places}f")


def row_scale(statistics, factor=1):
    exponents = [0]
    for method, row in statistics.items():
        mean = Decimal(str(row["mean"])) * factor
        if mean:
            exponents.append(mean.adjusted() + 1)
        if method != "prior":
            deviation = Decimal(str(row["std"])) * factor
            if deviation:
                exponents.append(deviation.adjusted() + 2)
    return min(exponents)


def metric_table(result, metric):
    if metric not in ("vlc", "w1"):
        raise ValueError("Only VLC and W1 appear in the paper tables")
    methods, factor = result["methods"], 100 if metric == "vlc" else 1
    header = [r"\textbf{Observable}", r"\textbf{Scale}", r"\textbf{Generation}"]
    header += [rf"\textbf{{\textsc{{{METHOD_LABELS[method]}}}}}" for method in methods]
    lines = [r"\begin{table}[p]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}",
             r"\begin{tabular}{lc" + "r" * (1 + len(methods)) + "}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    for item in result["spec"]["observables"]:
        stats = {method: row[metric] for method, row in result["metrics"][item["name"]].items()}
        exponent = row_scale(stats, factor)
        multiplier = Decimal(factor).scaleb(-exponent)
        values = sorted(set(stats[method]["mean"] for method in methods))
        cells = [item["table_label"], rf"$10^{{{exponent}}}$" if exponent else "$1$",
                 "$" + _fixed(Decimal(str(stats["prior"]["mean"])) * multiplier) + "$"]
        for method in methods:
            mean, deviation = stats[method]["mean"], stats[method]["std"]
            text = _fixed(Decimal(str(mean)) * multiplier)
            if mean == values[0]:
                text = rf"\boldsymbol{{{text}}}"
            elif len(values) > 1 and mean == values[1]:
                text = rf"\mathit{{{text}}}"
            cells.append("$" + text + r"\,\pm\," + _fixed(Decimal(str(deviation)) * multiplier) + "$")
        lines.append(" & ".join(cells) + r" \\")
    level = "Parton" if result["experiment"] == "yukawa" else "Particle"
    definition = (r"binned Vincze--Le Cam divergence to truth, reported as $100D_{\mathrm{VLC}}$, "
                  r"where $D_{\mathrm{VLC}}=\frac12\sum_{i:P_i+Q_i>0}(P_i-Q_i)^2/(P_i+Q_i)$."
                  if metric == "vlc" else r"unbinned Wasserstein distance $W_1$ to truth.")
    caption = (f"{level}-level {definition} Values are means and sample standard deviations across training runs. "
               "Entries are multiplied by the indicated row scale. "
               "The best method is boldface and the second best is italicized.")
    lines += [r"\bottomrule", r"\end{tabular}", r"\caption{" + caption + "}", r"\end{table}"]
    return "\n".join(lines)


def timing_table(timing):
    lines = [r"\begin{table}[p]\centering", r"\begin{tabular}{lr}\toprule",
             r"\textbf{Method} & \textbf{Wall Time [h]} \\\midrule"]
    for method, row in timing.items():
        lines.append(rf"\textsc{{{METHOD_LABELS[method]}}} & ${_fixed(row['mean'] / 3600, 2)}"
                     + rf"\pm {_fixed(row['std'] / 3600, 2)}$ \\")
    lines += [r"\bottomrule\end{tabular}", r"\caption{End-to-end training wall times, including I/O, "
              r"validation, and prediction. Errors give the sample standard deviation across training runs.}",
              r"\end{table}"]
    return "\n".join(lines)


def compile_document(output, figures, result, *, compile_pdf=True):
    output = Path(output).resolve()
    document = [r"\documentclass[12pt]{article}", r"\usepackage[landscape,margin=0.45in]{geometry}",
                r"\usepackage{amsmath,bm,booktabs,graphicx,bold-extra}",
                r"\pagestyle{empty}", r"\begin{document}"]
    for path in figures:
        relative = Path(path).resolve().relative_to(output).as_posix()
        document.append(r"\noindent\includegraphics[width=\linewidth,height=0.97\textheight,keepaspectratio]{"
                        + relative + r"}\clearpage")
    document.extend([metric_table(result, "vlc"), r"\clearpage", metric_table(result, "w1"), r"\clearpage"])
    if result.get("timing"):
        document += [r"\noindent\includegraphics[width=\linewidth,height=0.80\textheight,keepaspectratio]{figures/wall_time.pdf}",
                     r"\clearpage", timing_table(result["timing"])]
    document.append(r"\end{document}")
    source = output / "comparison.tex"
    source.write_text("\n".join(document) + "\n")
    if compile_pdf:
        if shutil.which("pdflatex") is None:
            raise RuntimeError("pdflatex is required to compile comparison.tex; install TeX Live or use --no-compile")
        with (output / "latex_build.log").open("w") as log:
            for _ in range(2):
                subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", source.name],
                               cwd=output, stdout=log, stderr=subprocess.STDOUT, check=True)
    return source


def _render_report(result, output, *, usetex, compile_pdf):
    experiment = result["experiment"]
    _write_json(output / "histograms.json", result["histograms"])
    _write_json(output / "metrics.json", dict(experiment=experiment, seeds=result["seeds"],
                methods=result["methods"], truth=result["metrics"]))
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["observable", "method", "metric", "mean", "seed_sd", "n_seeds"])
        for name, methods_data in result["metrics"].items():
            for method, metrics in methods_data.items():
                for metric, row in metrics.items():
                    factor = 100 if metric == "vlc" else 1
                    writer.writerow([name, method, "100_vlc" if metric == "vlc" else metric,
                                     factor * row["mean"], factor * row["std"], row["n_seeds"]])
    figures = draw_figures(experiment, result["histograms"], result["spec"], output / "figures", usetex=usetex)
    if result["timing"]:
        _write_json(output / "wall_time.json", result["timing"])
        draw_timing(result["timing"], output / "figures" / "wall_time.pdf", experiment=experiment, usetex=usetex)
    compile_document(output, figures, result, compile_pdf=compile_pdf)
    manifest = {key: value for key, value in result.items() if key not in ("histograms", "metrics", "spec")}
    manifest.update(status="complete", report_pdf="comparison.pdf" if compile_pdf else None,
        normalization="Full weighted test sample, including flows and undefined values",
        curve_uncertainty="Quadrature sum of seed sample SD and MC sampling error with shared-event covariance; fixed learned weights",
        ratio_uncertainty="Independent target MC uncertainty included once; undefined for empty target bins",
        metric_uncertainty="Sample standard deviation over training seeds; no metric sampling-error estimate",
        vlc="0.5 sum((P-Q)^2/(P+Q)); paper bins plus underflow, overflow, undefined; tables display 100 VLC",
        w1="Unbinned empirical W1 on full finite support; ln rho conditioned on finite values",
        timing_definition="Complete cohort end-to-end elapsed training seconds; omitted if any requested run lacks timing")
    _write_json(output / "report_manifest.json", manifest)
    return manifest


_MANAGED_OUTPUTS = ("histograms.json", "metrics.json", "metrics.csv", "wall_time.json",
                    "comparison.tex", "comparison.pdf", "comparison.aux", "comparison.log",
                    "comparison.out", "latex_build.log", "figures", "report_manifest.json")


def report(experiment, cache_dir, runs_dir, seeds=(17, 23, 41, 59), methods=None, output_dir=None,
           *, usetex=True, compile_pdf=True):
    """Require complete runs and publish a fresh, paper-only report atomically per file."""
    result = compute_report(experiment, cache_dir, runs_dir, seeds, methods)
    output = Path(output_dir) if output_dir is not None else Path(runs_dir) / "comparison"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary)
        manifest = _render_report(result, staging, usetex=usetex, compile_pdf=compile_pdf)
        output.mkdir(exist_ok=True)
        (output / "report_manifest.json").unlink(missing_ok=True)
        for name in _MANAGED_OUTPUTS:
            source, target = staging / name, output / name
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists() and not source.exists():
                target.unlink()
            if source.exists():
                source.replace(target)
    return manifest
