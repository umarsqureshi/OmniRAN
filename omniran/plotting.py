"""Publication plots with the manuscript's fixed style and observable groups."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from .observables import METHOD_LABELS, figure_groups

COLORS = dict(target="C0", prior="C7", omniran="C3", omnifold="C2", aussie="C1")


def plot_settings(usetex=True):
    import matplotlib
    settings = dict(matplotlib.rcParamsDefault)
    settings.update({"font.size": 26, "axes.labelsize": 26, "xtick.labelsize": 26,
            "ytick.labelsize": 26, "axes.titlesize": 26, "legend.fontsize": 22,
            "font.family": "serif", "font.serif": ["Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm", "text.usetex": usetex, "axes.linewidth": 1.,
            "pdf.fonttype": 42, "ps.fonttype": 42})
    return settings


def hist_curve(axis, edges, values, *, color, label=None, filled=False, open_ends=False):
    import matplotlib.pyplot as plt
    plt.sca(axis)
    valid = np.flatnonzero(np.isfinite(values))
    for group in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
        if not len(group):
            continue
        start, stop = int(group[0]), int(group[-1]) + 1
        local = edges[start:stop + 1]
        _, _, artists = plt.hist((local[:-1] + local[1:]) / 2, bins=local,
            weights=values[start:stop], density=False, histtype="stepfilled" if filled else "step",
            color=color, linewidth=2.1, linestyle="-", alpha=.5 if filled else 1., label=label)
        if open_ends and not filled:
            for artist in artists:
                vertices = artist.get_xy().copy()
                vertices[[0, -1], 1] = np.nan
                artist.set_xy(vertices)
        label = None


def panel_axes(container):
    grid = container.add_gridspec(2, 1, left=.15, right=.975, bottom=.18, top=.97,
                                 height_ratios=[3, 1], hspace=.08)
    top = container.add_subplot(grid[0])
    return top, container.add_subplot(grid[1], sharex=top)


def _headroom(axis, factor):
    if axis.get_yscale() == "log":
        low = axis._paper_log_minimum
        axis.set_ylim(low, low * (axis._paper_data_maximum / low) ** factor)
    else:
        axis.set_ylim(0., axis._paper_data_maximum * factor)


def draw_panel(top, ratio, table, item, level, *, usetex=True):
    from matplotlib.ticker import LogLocator, MaxNLocator, ScalarFormatter
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    edges, curves = np.asarray(table["edges"]), table["curves"]
    centers = (edges[:-1] + edges[1:]) / 2
    xmax = item.get("x_max")
    limits = (edges[0], edges[-1] if xmax is None else min(xmax, edges[-1]))
    visible = (edges[:-1] < limits[1]) & (edges[1:] > limits[0])
    labels = dict(target="Truth" if level == "truth" else "Data",
                  prior="Generation" if level == "truth" else "Simulation")
    labels.update({key: rf"\textsc{{{value}}}" if usetex else value
                   for key, value in METHOD_LABELS.items()})
    largest = max(float(np.max((np.asarray(c["density"]) + np.asarray(c["error"]))[visible]))
                  for c in curves.values())
    order = ["target", "prior"] + [m for m in ("omniran", "omnifold", "aussie") if m in curves]
    for method in order:
        curve = curves[method]
        hist_curve(top, edges, np.asarray(curve["density"]), color=COLORS[method],
                   label=labels[method], filled=method == "target")
        top.errorbar(centers, curve["density"], yerr=curve["error"], fmt="none", color=COLORS[method],
                     elinewidth=1.15, capsize=2., capthick=1., alpha=.9, zorder=5)
        if method != "target":
            valid = np.asarray(curve["ratio_defined"], dtype=bool)
            hist_curve(ratio, edges, np.where(valid, curve["ratio"], np.nan),
                       color=COLORS[method], open_ends=True)
            ratio.errorbar(centers[valid], np.asarray(curve["ratio"])[valid],
                yerr=np.asarray(curve["ratio_error"])[valid], fmt="none", color=COLORS[method],
                elinewidth=1.1, capsize=2., capthick=1.)
    top.set(xlim=limits, ylabel="Probability Density")
    top.tick_params(labelbottom=False)
    top._paper_data_maximum = max(largest, 1e-10)
    top._paper_histogram_table = table
    if item.get("log_y", False):
        densities = np.concatenate([np.asarray(c["density"])[visible] for c in curves.values()])
        positive = densities[np.isfinite(densities) & (densities > 0)]
        if not len(positive):
            raise ValueError("Logarithmic axes require positive density")
        top._paper_log_minimum = float(positive.min()) * .5
        top.set_yscale("log")
        top.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    else:
        top.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-3, 4))
        top.yaxis.set_major_formatter(formatter)
    _headroom(top, 1.12)
    handles = [Patch(facecolor=COLORS["target"], edgecolor=COLORS["target"], alpha=.5, label=labels["target"])]
    handles += [Line2D([], [], color=COLORS[m], linewidth=2.1, label=labels[m])
                for m in order if m != "target"]
    legend = top.legend(handles=handles, loc="upper right", fontsize=22, frameon=True, framealpha=.5)
    ratio.axhline(1., color="C0", linewidth=1., alpha=.7, zorder=0)
    ratio.set(xlim=limits, ylim=(.8, 1.2), xlabel=item["label"], ylabel="Ratio")
    ratio.set_yticks([.8, 1., 1.2])
    ratio.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    for axis in (top, ratio):
        axis.tick_params(direction="in", top=True, right=True, length=5., width=1., pad=6)
        axis.grid(False)
    return legend


def choose_legend(legend, renderer):
    axis, candidates = legend.axes, []
    table = axis._paper_histogram_table
    edges = np.asarray(table["edges"])
    handles, labels = legend.legend_handles, [text.get_text() for text in legend.get_texts()]
    for columns, headrooms in ((1, (1.12, 1.25, 1.4)), (2, (1.12, 1.25, 1.4, 1.6))):
        legend = axis.legend(handles=handles, labels=labels, ncol=columns,
                             fontsize=22, frameon=True, framealpha=.5)
        for headroom in headrooms:
            _headroom(axis, headroom)
            for priority, location in enumerate(("upper right", "upper left", "upper center",
                                                 "lower right", "lower left", "lower center")):
                legend.set_loc(location)
                bounds, outer = legend.get_window_extent(renderer), axis.get_window_extent(renderer)
                if not (outer.contains(bounds.x0, bounds.y0) and outer.contains(bounds.x1, bounds.y1)):
                    continue
                low, high = axis.transData.inverted().transform([[bounds.x0, bounds.y0], [bounds.x1, bounds.y1]])
                covered = 0
                for curve in table["curves"].values():
                    density, error = np.asarray(curve["density"]), np.asarray(curve["error"])
                    covered += int(np.sum((edges[:-1] < high[0]) & (edges[1:] > low[0])
                                          & (density + error > low[1]) & (density - error < high[1])))
                candidates.append((covered, headroom, columns, priority, location))
        if candidates and min(item[0] for item in candidates) == 0:
            break
    if not candidates:
        raise ValueError("No legend location fits inside the axes")
    _, headroom, columns, _, location = min(candidates)
    _headroom(axis, headroom)
    axis.legend(handles=handles, labels=labels, ncol=columns, loc=location,
                fontsize=22, frameon=True, framealpha=.5)


def draw_figures(experiment, tables, spec, output_dir, *, usetex=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output_dir)
    singles = output / "observables"
    singles.mkdir(parents=True, exist_ok=True)
    items = {item["name"]: item for item in spec["observables"]}
    files = []
    with plt.rc_context(plot_settings(usetex)):
        for stem, panels in figure_groups(experiment, spec):
            rows = math.ceil(len(panels) / 3)
            figure = plt.figure(figsize=(27., 9. * rows))
            subfigures = figure.subfigures(rows, 3, squeeze=False, wspace=0., hspace=0.)
            legends = []
            for index, (level, name) in enumerate(panels):
                top, ratio = panel_axes(subfigures[index // 3, index % 3])
                legends.append(draw_panel(top, ratio, tables[level][name], items[name], level, usetex=usetex))
                single = plt.figure(figsize=(9., 9.))
                top, ratio = panel_axes(single)
                legend = draw_panel(top, ratio, tables[level][name], items[name], level, usetex=usetex)
                single.canvas.draw()
                choose_legend(legend, single.canvas.get_renderer())
                single.savefig(singles / f"{experiment}_{level}_{name}.pdf", bbox_inches="tight")
                single.savefig(singles / f"{experiment}_{level}_{name}.png", bbox_inches="tight", dpi=120)
                plt.close(single)
            figure.canvas.draw()
            for legend in legends:
                choose_legend(legend, figure.canvas.get_renderer())
            figure.savefig(output / f"{stem}.pdf", bbox_inches="tight")
            figure.savefig(output / f"{stem}.png", bbox_inches="tight", dpi=100)
            plt.close(figure)
            files.append(output / f"{stem}.pdf")
    return files


def draw_timing(timing, path, *, experiment, usetex=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    titles = {
        "leading_jet": "$Z$ + Jets Leading Jet Experiment",
        "yukawa": "Parton-level $tHj$ Yukawa Experiment",
        "h1": "H1 Deep Inelastic Scattering",
    }
    methods = [method for method in ("omniran", "omnifold", "aussie") if method in timing]
    settings = plot_settings(usetex)
    settings.update({"font.size": 28, "axes.labelsize": 28, "axes.titlesize": 30,
                     "xtick.labelsize": 28, "ytick.labelsize": 28})
    with plt.rc_context(settings):
        figure, axis = plt.subplots(figsize=(9, 9))
        mean = np.array([timing[m]["mean"] / 3600 for m in methods])
        error = np.array([timing[m]["std"] / 3600 for m in methods])
        x = np.arange(len(methods), dtype=float) + (3 - len(methods)) / 2
        axis.bar(x, mean, color=[COLORS[m] for m in methods], width=.55, alpha=.75)
        axis.errorbar(x, mean, yerr=error, fmt="none", color="black", capsize=6, elinewidth=1.7)
        labels = [rf"\textsc{{{METHOD_LABELS[m]}}}" if usetex else METHOD_LABELS[m] for m in methods]
        axis.set_xticks(x, labels)
        axis.set_ylabel("End-to-End Training Time [Hours]", labelpad=12)
        axis.set_title(titles[experiment], pad=24, linespacing=1.15)
        axis.set_ylim(0, float(np.max(mean + error)) * 1.15)
        axis.tick_params(direction="in", top=True, right=True)
        axis.tick_params(axis="x", pad=14)
        axis.grid(axis="y", alpha=.16)
        axis.set_axisbelow(True)
        axis.set_xlim(-.4025, 2.4025)
        figure.savefig(path, bbox_inches="tight")
        plt.close(figure)
