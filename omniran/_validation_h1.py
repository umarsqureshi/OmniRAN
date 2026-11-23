"""Joint observable SWD for H1 with nominal MC weights at both levels.

The caller supplies held-out datasets and positions. ``score`` accepts learned
multiplicative ratios, and incorporates the source nominal weights itself.
The target CDF, centering and scales use target nominal weights. This module
never opens target truth or reads another physical level from a dataset.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import numbers

import numpy as np
from scipy.stats import wasserstein_distance

from ._validation_jets import _Projection, _index_hash


def _names(dataset):
    return tuple(getattr(dataset, "observable_names", tuple(dataset.observables)))


def _positions(dataset, positions, label, names):
    positions = np.asarray(positions)
    if positions.ndim != 1 or positions.dtype.kind not in "iu":
        raise ValueError(f"{label} positions must be a one-dimensional integer array")
    if not len(positions):
        raise ValueError(f"{label} validation selection must be nonempty")
    if np.any(positions < 0) or np.any(positions >= len(dataset.indices)):
        raise ValueError(f"{label} validation positions are out of bounds")
    indices = np.asarray(dataset.indices[positions], dtype=np.int64)
    values = np.column_stack([dataset.observables[name][indices] for name in names]).astype(np.float64)
    return indices, values


def _categories(values, names):
    result = {}
    for i, name in enumerate(names):
        result[f"{name}:nan"] = np.isnan(values[:, i])
        result[f"{name}:positive_infinity"] = np.isposinf(values[:, i])
        result[f"{name}:negative_infinity"] = np.isneginf(values[:, i])
    return result


def _normalize(weights, size, label):
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (size,) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError(f"{label} weights must be finite, nonnegative and aligned")
    maximum = float(weights.max()) if size else 0.
    if maximum <= 0:
        raise ValueError(f"{label} weights must have positive mass")
    normalized = weights / maximum
    normalized /= normalized.sum()
    return normalized


def nominal_weights(dataset, positions):
    """Read nominal weights by global cache row, never by split position."""
    base = getattr(dataset, "base_weights", None)
    if base is None:
        base = getattr(dataset, "nominal_weights", None)
    if base is None:
        raise ValueError("H1 dataset must expose nominal MC weights")
    indices = np.asarray(dataset.indices[np.asarray(positions)], dtype=np.int64)
    values = np.asarray(base[indices], dtype=np.float64)
    _normalize(values, len(indices), "nominal")
    return values


def combined_source_weights(nominal, learned):
    """Normalized nominal-times-learned masses without product overflow."""
    nominal, learned = np.asarray(nominal, dtype=np.float64), np.asarray(learned, dtype=np.float64)
    _normalize(nominal, len(nominal), "source nominal")
    _normalize(learned, len(nominal), "learned source")
    active = (nominal > 0) & (learned > 0)
    if not active.any():
        raise ValueError("nominal and learned source weights have no shared positive mass")
    logarithm = np.log(nominal[active]) + np.log(learned[active])
    result = np.zeros_like(nominal)
    result[active] = np.exp(logarithm - logarithm.max())
    return result / result.sum()


def weighted_quantile(values, quantiles, weights):
    """Midpoint-CDF quantiles, with the original percentile for uniform MC.

    The definition is fixed before training. The uniform-weight special case
    reproduces the leading-jet target centering/scaling exactly.
    """
    values, weights = np.asarray(values, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    keep = weights > 0
    values, weights = values[keep], weights[keep]
    if not len(values):
        raise ValueError("weighted quantiles require positive finite mass")
    if np.all(weights == weights[0]):
        return np.quantile(values, quantiles)
    order = np.argsort(values, kind="stable")
    values, weights = values[order], _normalize(weights[order], len(weights), "quantile")
    cumulative = np.cumsum(weights) - .5 * weights
    return np.interp(quantiles, cumulative, values)


def _target_scale(values, weights):
    good = np.isfinite(values) & (weights > 0)
    finite = values[good]
    if not len(finite):
        return 0., 1., "unit_no_finite_target"
    probabilities = _normalize(weights[good], len(finite), "finite target")
    q25, center, q75 = weighted_quantile(finite, [.25, .5, .75], probabilities)
    scale, method = float(q75 - q25), "target_weighted_finite_iqr"
    if scale <= 0:
        mean = np.dot(probabilities, finite)
        scale = float(np.sqrt(np.dot(probabilities, np.square(finite - mean))))
        method = "target_weighted_finite_population_std"
    if scale <= 0:
        scale, method = 1., "unit_constant_target"
    if not np.isfinite(center) or not np.isfinite(scale):
        raise ValueError("nonfinite weighted target scale")
    return float(center), scale, method


class WeightedProjection(_Projection):
    """The existing cached exact W1 geometry, with a weighted target CDF."""

    @classmethod
    def build(cls, source, target, target_weights):
        index_type = np.int32 if len(source) < np.iinfo(np.int32).max else np.int64
        source_order = np.argsort(source, kind="stable").astype(index_type)
        target_order = np.argsort(target, kind="stable")
        sx, sy = source[source_order], target[target_order]
        target_prob = _normalize(target_weights, len(target), "projection target")
        cumulative = np.concatenate(([0.], np.cumsum(target_prob[target_order])))
        cumulative /= cumulative[-1]
        grid = np.sort(np.concatenate((sx, sy)), kind="stable")
        intervals = np.diff(grid)
        good = intervals > 0
        left = grid[:-1][good]
        return cls(source_order,
                   np.searchsorted(sx, left, side="right").astype(index_type),
                   cumulative[np.searchsorted(sy, left, side="right")], intervals[good])


def _weight_hash(weights):
    return hashlib.sha256(np.asarray(weights, dtype="<f8").tobytes()).hexdigest()


class HolisticValidation:
    """Fixed weighted joint SWD; score input is the learned ratio only."""

    def __init__(self, source, target, source_positions, target_positions,
                 projections=256, seed=12345):
        if not isinstance(projections, numbers.Integral) or projections < 1:
            raise ValueError("projections must be a positive integer")
        self.features = _names(source)
        if not self.features or self.features != _names(target):
            raise ValueError("source and target must have the same ordered observables")
        source_level, target_level = getattr(source, "level", None), getattr(target, "level", None)
        if source_level is not None and target_level is not None and source_level != target_level:
            raise ValueError("source and target validation datasets must have the same level")
        source_ids, x = _positions(source, source_positions, "source", self.features)
        target_ids, y = _positions(target, target_positions, "target", self.features)
        self.n_source, self.n_target = len(x), len(y)
        self.projections, self.seed = int(projections), int(seed)
        self._source_nominal = nominal_weights(source, source_positions).copy()
        self._target_nominal = nominal_weights(target, target_positions).copy()
        self._target_prob = _normalize(self._target_nominal, self.n_target, "target")
        self._source_categories, self._target_categories = _categories(x, self.features), _categories(y, self.features)
        scale_entries = [_target_scale(y[:, i], self._target_prob) for i in range(len(self.features))]
        center, scale, methods = zip(*scale_entries)
        center_array, scale_array = np.asarray(center), np.asarray(scale)
        sx = (np.where(np.isfinite(x), x, center_array) - center_array) / scale_array
        sy = (np.where(np.isfinite(y), y, center_array) - center_array) / scale_array
        active = [name for name in self._source_categories
                  if self._source_categories[name].any() or self._target_categories[name].any()]
        self.representation_features = list(self.features) + active
        self._source_representation = np.column_stack([sx] + [self._source_categories[name] for name in active])
        self._target_representation = np.column_stack([sy] + [self._target_categories[name] for name in active])
        if not np.isfinite(self._source_representation).all() or not np.isfinite(self._target_representation).all():
            raise ValueError("standardized validation values overflowed; no clipping was applied")
        self.directions = np.random.default_rng(self.seed).normal(
            size=(len(self.representation_features), self.projections))
        self.directions /= np.linalg.norm(self.directions, axis=0)
        px, py = self._source_representation @ self.directions, self._target_representation @ self.directions
        if not np.isfinite(px).all() or not np.isfinite(py).all():
            raise ValueError("projected validation values overflowed; no clipping was applied")
        self._geometry = tuple(WeightedProjection.build(px[:, i], py[:, i], self._target_prob)
                               for i in range(self.projections))
        self._metadata = {
            "metric": "joint_sliced_wasserstein_1", "version": 1, "dataset": "h1_matched_full_events",
            "h1_weighting_version": 1, "features": list(self.features),
            "representation_features": self.representation_features,
            "source_level": source_level, "target_level": target_level,
            "n_source": self.n_source, "n_target": self.n_target,
            "source_event_indices_sha256": _index_hash(source_ids),
            "target_event_indices_sha256": _index_hash(target_ids),
            "source_nominal_weights_sha256": _weight_hash(self._source_nominal),
            "target_nominal_weights_sha256": _weight_hash(self._target_nominal),
            "projections": self.projections, "projection_seed": self.seed,
            "target_center": list(center), "target_scale": list(scale), "target_scale_method": list(methods),
            "target_quantile_method": "midpoint_weighted_cdf;uniform_weights_numpy_percentile",
            "target_finite_count": np.isfinite(y).sum(axis=0).tolist(),
            "nonfinite_policy": "median_numeric_imputation_with_distinct_nan_posinf_neginf_indicators",
            "indicator_scale": 1., "tail_clipping": False, "n_dropped_source": 0, "n_dropped_target": 0,
            "score_input": "learned_ratio;source_nominal_weights_multiplied_internally",
            "normalization": "global_source_nominal_times_learned;global_target_nominal",
            "geometry_cache_bytes": sum(projection.nbytes for projection in self._geometry),
        }

    def metadata(self):
        return deepcopy(self._metadata)

    def score(self, weights):
        normalized = combined_source_weights(self._source_nominal, weights)
        distances = np.asarray([projection.distance(normalized) for projection in self._geometry])
        if not np.isfinite(distances).all():
            raise ValueError("weighted validation distances overflowed")
        categories = {name: {
            "source_count": int(mask.sum()), "source_unweighted_fraction": float(mask.mean()),
            "source_weighted_fraction": float(normalized[mask].sum()),
            "target_count": int(self._target_categories[name].sum()),
            "target_unweighted_fraction": float(self._target_categories[name].mean()),
            "target_fraction": float(self._target_prob[self._target_categories[name]].sum()),
        } for name, mask in self._source_categories.items()}
        distance = float(distances.mean())
        return {
            "score": distance, "projected_w1": distance,
            "projection_quantiles": {key: float(value) for key, value in zip(
                ("min", "p25", "median", "p75", "max"), np.percentile(distances, (0, 25, 50, 75, 100)))},
            "per_projection": distances.tolist(), "features": list(self.features),
            "representation_features": list(self.representation_features),
            "n_source": self.n_source, "n_target": self.n_target,
            "n_dropped_source": 0, "n_dropped_target": 0,
            "projections": self.projections, "projection_seed": self.seed,
            "ess_fraction": float(1 / (self.n_source * np.square(normalized).sum())),
            "target_ess_fraction": float(1 / (self.n_target * np.square(self._target_prob).sum())),
            "category_fractions": categories,
        }

    __call__ = score

