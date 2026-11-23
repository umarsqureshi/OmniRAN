"""Leading-jet joint-SWD protocol applied to Yukawa event observables.

All detector observables from the upstream Yukawa definition are included.
Missing objects yield explicit NaN indicators; no jets or soft-drop-specific
categories are invented. The projection/CDF implementation is shared with the
leading-jet study. Target truth is never opened by this module.
"""
from __future__ import annotations

from copy import deepcopy
import numbers

import numpy as np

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
    for index, name in enumerate(names):
        column = values[:, index]
        result[f"{name}:nan"] = np.isnan(column)
        result[f"{name}:positive_infinity"] = np.isposinf(column)
        result[f"{name}:negative_infinity"] = np.isneginf(column)
    return result


class HolisticValidation:
    """Fixed exact weighted sliced W1 with target median/IQR standardization.

Same finite-target scaling fallbacks, fixed private RNG, no tail clipping and
global weight normalization as the leading-jet protocol. The observable list
is taken from the supplied dataset; source and target must have identical
ordered observable definitions and physical levels.
    """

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
        self._source_categories = _categories(x, self.features)
        self._target_categories = _categories(y, self.features)
        center, scale, methods, finite_counts = [], [], [], []
        for index, name in enumerate(self.features):
            finite_target = y[np.isfinite(y[:, index]), index]
            finite_counts.append(len(finite_target))
            if len(finite_target):
                current_center = float(np.median(finite_target))
                current_scale = float(np.subtract(*np.percentile(finite_target, (75, 25))))
                method = "target_finite_iqr"
                if current_scale <= 0:
                    current_scale = float(finite_target.std())
                    method = "target_finite_population_std"
                if current_scale <= 0:
                    current_scale, method = 1.0, "unit_constant_target"
            else:
                current_center, current_scale, method = 0.0, 1.0, "unit_no_finite_target"
            if not np.isfinite(current_center) or not np.isfinite(current_scale):
                raise ValueError(f"nonfinite target scale for {name}")
            center.append(current_center); scale.append(current_scale); methods.append(method)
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
        self._geometry = tuple(_Projection.build(px[:, i], py[:, i]) for i in range(self.projections))
        self._metadata = {
            "metric": "joint_sliced_wasserstein_1", "version": 1, "dataset": "yukawa_tHj",
            "features": list(self.features), "representation_features": self.representation_features,
            "source_level": source_level, "target_level": target_level,
            "n_source": self.n_source, "n_target": self.n_target,
            "source_event_indices_sha256": _index_hash(source_ids),
            "target_event_indices_sha256": _index_hash(target_ids),
            "projections": self.projections, "projection_seed": self.seed,
            "target_center": center, "target_scale": scale, "target_scale_method": methods,
            "target_finite_count": finite_counts,
            "nonfinite_policy": "median_numeric_imputation_with_distinct_nan_posinf_neginf_indicators",
            "indicator_scale": 1.0, "tail_clipping": False, "n_dropped_source": 0, "n_dropped_target": 0,
            "normalization": "global_all_selected_source_weights;uniform_all_selected_target_events",
            "geometry_cache_bytes": sum(projection.nbytes for projection in self._geometry),
        }

    def metadata(self):
        return deepcopy(self._metadata)

    def score(self, weights):
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (self.n_source,) or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("validation weights must be finite, nonnegative, and match source selection")
        maximum = float(weights.max())
        if maximum <= 0:
            raise ValueError("validation weights must have positive total mass")
        normalized = weights / maximum
        normalized /= normalized.sum()
        distances = np.asarray([projection.distance(normalized) for projection in self._geometry])
        if not np.isfinite(distances).all():
            raise ValueError("weighted validation distances overflowed")
        categories = {name: {
            "source_count": int(mask.sum()), "source_unweighted_fraction": float(mask.mean()),
            "source_weighted_fraction": float(normalized[mask].sum()),
            "target_count": int(self._target_categories[name].sum()),
            "target_fraction": float(self._target_categories[name].mean()),
        } for name, mask in self._source_categories.items()}
        distance = float(distances.mean())
        return {
            "score": distance, "projected_w1": distance,
            "projection_quantiles": {key: float(value) for key, value in zip(
                ("min", "p25", "median", "p75", "max"), np.percentile(distances, (0, 25, 50, 75, 100)))},
            "per_projection": distances.tolist(),
            "features": list(self.features), "representation_features": list(self.representation_features),
            "n_source": self.n_source, "n_target": self.n_target,
            "n_dropped_source": 0, "n_dropped_target": 0,
            "projections": self.projections, "projection_seed": self.seed,
            "ess_fraction": float(1 / (self.n_source * np.square(normalized).sum())),
            "category_fractions": categories,
        }

    __call__ = score

