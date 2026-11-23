"""Normalized weighted histograms, sampling errors, and closure distances."""
from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance


def normalize_weights(weights):
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or not len(weights):
        raise ValueError("Weights must be a nonempty vector")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.max() <= 0:
        raise ValueError("Weights must be finite, nonnegative, and have positive total")
    scaled = weights / weights.max()
    return scaled / scaled.sum()


def bin_indices(values, edges):
    values, edges = np.asarray(values), np.asarray(edges, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
        raise ValueError("Histogram edges must be finite and strictly increasing")
    index = np.searchsorted(edges, values, side="right") - 1
    index[values == edges[-1]] = len(edges) - 2
    valid = np.isfinite(values) & (index >= 0) & (index < len(edges) - 1)
    return index, valid


def _counts(index, valid, weights, n_bins):
    return np.bincount(index[valid], weights=weights[valid], minlength=n_bins)


def histogram_probabilities(values, edges, weights, *, infinities_as_flow=False):
    """Visible bins followed by underflow, overflow, and undefined categories."""
    values, edges = np.asarray(values), np.asarray(edges)
    weights = normalize_weights(weights)
    if values.shape != weights.shape:
        raise ValueError("Values and weights must align")
    index, valid = bin_indices(values, edges)
    finite = np.isfinite(values)
    defined = ~np.isnan(values) if infinities_as_flow else finite
    masks = (defined & (values < edges[0]), defined & (values > edges[-1]), ~defined)
    probabilities = np.r_[_counts(index, valid, weights, len(edges) - 1),
                          [weights[mask].sum() for mask in masks]]
    if not np.isclose(probabilities.sum(), 1.0, atol=2e-12, rtol=0):
        raise ValueError("Histogram categories do not cover the complete sample")
    return probabilities


def vlc_divergence(probability, reference):
    probability, reference = np.asarray(probability), np.asarray(reference)
    if probability.shape != reference.shape or np.any(probability < 0) or np.any(reference < 0):
        raise ValueError("VLC inputs must be aligned nonnegative probabilities")
    if not np.all(np.isfinite(probability)) or not np.all(np.isfinite(reference)):
        raise ValueError("VLC inputs must be finite")
    if not np.isclose(probability.sum(), 1.) or not np.isclose(reference.sum(), 1.):
        raise ValueError("VLC inputs must sum to one")
    denominator = probability + reference
    return float(.5 * np.sum(np.divide((probability - reference) ** 2, denominator,
                         out=np.zeros_like(denominator, dtype=float), where=denominator > 0)))


def weighted_wasserstein(source, target, source_weights, target_weights):
    """Unbinned W1 on each distribution's finite support, without plot-range cuts."""
    source, target = np.asarray(source), np.asarray(target)
    source_weights, target_weights = normalize_weights(source_weights), normalize_weights(target_weights)
    if source.shape != source_weights.shape or target.shape != target_weights.shape:
        raise ValueError("W1 values and weights must align")
    sx, sy = np.isfinite(source), np.isfinite(target)
    if source_weights[sx].sum() <= 0 or target_weights[sy].sum() <= 0:
        raise ValueError("W1 requires positive weight on finite values in both samples")
    return float(wasserstein_distance(source[sx], target[sy],
                 u_weights=source_weights[sx], v_weights=target_weights[sy]))


def closure_metrics(source, target, edges, source_weights, target_weights, *, infinities_as_flow=False):
    p = histogram_probabilities(source, edges, source_weights, infinities_as_flow=infinities_as_flow)
    q = histogram_probabilities(target, edges, target_weights, infinities_as_flow=infinities_as_flow)
    return dict(vlc=vlc_divergence(p, q),
                w1=weighted_wasserstein(source, target, source_weights, target_weights))


def ensemble_curve(values, edges, weights):
    """Average normalized densities; seed SD and shared-event MC covariance.

    Each seed is evaluated on the same events. MC variance is the squared
    influence function of the average, including the normalization covariance.
    """
    values, edges = np.asarray(values), np.asarray(edges, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 2 or weights.shape[1] != len(values) or not len(weights):
        raise ValueError("Expected a nonempty (seeds, events) weight matrix")
    weights = np.stack([normalize_weights(row) for row in weights])
    index, valid = bin_indices(values, edges)
    n_bins, n_runs = len(edges) - 1, len(weights)
    probability = np.array([_counts(index, valid, w, n_bins) for w in weights])
    variance = np.zeros(n_bins)
    for s in range(n_runs):
        for t in range(s, n_runs):
            cross = weights[s] * weights[t]
            local = _counts(index, valid, cross, n_bins)
            covariance = ((1 - probability[s] - probability[t]) * local
                          + probability[s] * probability[t] * cross.sum())
            variance += (1 if s == t else 2) * covariance
    variance /= n_runs ** 2
    if variance.min() < -1e-15:
        raise ValueError("Negative MC variance beyond roundoff")
    width = np.diff(edges)
    mc = np.sqrt(np.maximum(variance, 0)) / width
    spread = probability.std(axis=0, ddof=1) / width if n_runs > 1 else np.zeros(n_bins)
    return dict(density=probability.mean(axis=0) / width, mc_error=mc,
                run_sd=spread, error=np.hypot(mc, spread), per_run_density=probability / width)


def add_ratios(curves):
    target = curves["target"]
    q, error = np.asarray(target["density"]), np.asarray(target["mc_error"])
    valid = q > 0
    for key, curve in curves.items():
        p, dp = np.asarray(curve["density"]), np.asarray(curve["error"])
        ratio, dr = np.zeros_like(q), np.zeros_like(q)
        ratio[valid] = p[valid] / q[valid]
        if key != "target":
            dr[valid] = np.sqrt((dp[valid] / q[valid]) ** 2
                               + (p[valid] * error[valid] / q[valid] ** 2) ** 2)
        curve.update(ratio=ratio, ratio_error=dr, ratio_defined=valid.copy())
    return curves


def summarize(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("Every requested run must have a finite metric")
    return dict(mean=float(values.mean()), std=float(values.std(ddof=1)) if len(values) > 1 else 0.,
                n_seeds=len(values), values=values.tolist())
