"""Fixed joint observable validation with exact weighted empirical CDFs.

The caller supplies already selected datasets at the intended physical level.
This module never loads particles, opens a dataset, or reads target truth.  It
does not clip tails or drop events.  Nonfinite measurements become a median
numeric coordinate plus explicit categorical indicators, and zero/negative
soft-drop masses have their own indicators.  Projection directions and target
scaling are fixed before any model weights are supplied.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import numbers

import numpy as np

from .data.leading_jet import OBSERVABLE_NAMES


def _positions(dataset, positions, label):
    positions = np.asarray(positions)
    if positions.ndim != 1 or positions.dtype.kind not in "iu":
        raise ValueError(f"{label} positions must be a one-dimensional integer array")
    if not len(positions):
        raise ValueError(f"{label} validation selection must be nonempty")
    if np.any(positions < 0) or np.any(positions >= len(dataset.indices)):
        raise ValueError(f"{label} validation positions are out of bounds")
    indices = np.asarray(dataset.indices[positions], dtype=np.int64)
    values = np.column_stack([dataset.observables[name][indices]
                              for name in OBSERVABLE_NAMES]).astype(np.float64)
    return indices, values


def _index_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def _categories(values):
    result = {}
    for index, name in enumerate(OBSERVABLE_NAMES):
        column = values[:, index]
        result[f"{name}:nan"] = np.isnan(column)
        result[f"{name}:positive_infinity"] = np.isposinf(column)
        result[f"{name}:negative_infinity"] = np.isneginf(column)
    softdrop = values[:, OBSERVABLE_NAMES.index("softdrop_mass")]
    result["softdrop_mass:zero"] = softdrop == 0
    result["softdrop_mass:negative_finite"] = np.isfinite(softdrop) & (softdrop < 0)
    return result


@dataclass(frozen=True)
class _Projection:
    source_order: np.ndarray
    source_cdf_indices: np.ndarray
    target_cdf: np.ndarray
    interval_lengths: np.ndarray

    @classmethod
    def build(cls, source, target):
        # Source order is reused for every new set of generator weights.  CDF
        # indices use the right edge of ties, matching scipy's W1 convention.
        index_type = np.int32 if len(source) < np.iinfo(np.int32).max else np.int64
        order = np.argsort(source, kind="stable").astype(index_type)
        sorted_source = source[order]
        sorted_target = np.sort(target, kind="stable")
        grid = np.sort(np.concatenate((sorted_source, sorted_target)), kind="stable")
        intervals = np.diff(grid)
        nonzero = intervals > 0
        left = grid[:-1][nonzero]
        return cls(
            order,
            np.searchsorted(sorted_source, left, side="right").astype(index_type),
            np.searchsorted(sorted_target, left, side="right") / float(len(target)),
            intervals[nonzero],
        )

    def distance(self, normalized_weights):
        source_cdf = np.empty(len(normalized_weights) + 1, dtype=np.float64)
        source_cdf[0] = 0.0
        np.cumsum(normalized_weights[self.source_order], out=source_cdf[1:])
        # Correct summation-order roundoff; all selected events remain in the
        # same globally normalized empirical measure for every projection.
        source_cdf /= source_cdf[-1]
        difference = np.abs(source_cdf[self.source_cdf_indices] - self.target_cdf)
        return float(np.dot(difference, self.interval_lengths))

    @property
    def nbytes(self):
        return sum(array.nbytes for array in (
            self.source_order, self.source_cdf_indices, self.target_cdf,
            self.interval_lengths))


class HolisticValidation:
    """Cached sliced W1 on all 14 observables and explicit invalid categories.

    ``source_positions`` and ``target_positions`` index each dataset's split,
    exactly as in the existing validation utilities. ``weights`` supplied to
    :meth:`score` must follow ``source_positions`` order and may include zeros.
    Scaling uses finite target validation values only: median and IQR, falling
    back to population standard deviation, then 1 for a constant/missing column.
    Indicator coordinates have scale 1 (no prevalence-dependent amplification).

    Random directions use a private ``numpy.random.Generator``.  Training RNG
    state is unchanged, and all repeated scores use identical projections and
    selected events. Construction caches sort/CDF geometry; scoring does not
    sort, resample, retrain, or discard observations.
    """

    def __init__(self, source, target, source_positions, target_positions,
                 projections=256, seed=12345):
        if not isinstance(projections, numbers.Integral) or projections < 1:
            raise ValueError("projections must be a positive integer")
        source_level, target_level = getattr(source, "level", None), getattr(target, "level", None)
        if source_level is not None and target_level is not None and source_level != target_level:
            raise ValueError("source and target validation datasets must have the same level")
        source_ids, x = _positions(source, source_positions, "source")
        target_ids, y = _positions(target, target_positions, "target")
        self.n_source, self.n_target = len(x), len(y)
        self.projections, self.seed = int(projections), int(seed)
        self._source_categories, self._target_categories = _categories(x), _categories(y)
        center, scale, methods, finite_counts = [], [], [], []
        for index in range(len(OBSERVABLE_NAMES)):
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
                raise ValueError(f"nonfinite target scale for {OBSERVABLE_NAMES[index]}")
            center.append(current_center)
            scale.append(current_scale)
            methods.append(method)
        center_array, scale_array = np.asarray(center), np.asarray(scale)
        # Imputation is accompanied by a distinct coordinate for each observed
        # category, so an absent value cannot silently masquerade as the median.
        standardized_x = (np.where(np.isfinite(x), x, center_array) - center_array) / scale_array
        standardized_y = (np.where(np.isfinite(y), y, center_array) - center_array) / scale_array
        active_categories = [name for name in self._source_categories
                             if name.startswith("softdrop_mass:") and name in (
                                 "softdrop_mass:zero", "softdrop_mass:negative_finite")
                             or self._source_categories[name].any() or self._target_categories[name].any()]
        self.representation_features = list(OBSERVABLE_NAMES) + active_categories
        self._source_representation = np.column_stack(
            [standardized_x] + [self._source_categories[name] for name in active_categories])
        self._target_representation = np.column_stack(
            [standardized_y] + [self._target_categories[name] for name in active_categories])
        if not np.isfinite(self._source_representation).all() or not np.isfinite(self._target_representation).all():
            raise ValueError("standardized validation values overflowed; no clipping was applied")
        directions = np.random.default_rng(self.seed).normal(
            size=(len(self.representation_features), self.projections))
        directions /= np.linalg.norm(directions, axis=0)
        self.directions = directions
        projected_source = self._source_representation @ directions
        projected_target = self._target_representation @ directions
        if not np.isfinite(projected_source).all() or not np.isfinite(projected_target).all():
            raise ValueError("projected validation values overflowed; no clipping was applied")
        self._geometry = tuple(_Projection.build(projected_source[:, i], projected_target[:, i])
                               for i in range(self.projections))
        self._metadata = {
            "metric": "joint_sliced_wasserstein_1", "version": 1,
            "features": list(OBSERVABLE_NAMES), "representation_features": self.representation_features,
            "source_level": source_level, "target_level": target_level,
            "n_source": self.n_source, "n_target": self.n_target,
            "source_event_indices_sha256": _index_hash(source_ids),
            "target_event_indices_sha256": _index_hash(target_ids),
            "projections": self.projections, "projection_seed": self.seed,
            "target_center": center, "target_scale": scale, "target_scale_method": methods,
            "target_finite_count": finite_counts,
            "nonfinite_policy": "median_numeric_imputation_with_distinct_nan_posinf_neginf_indicators",
            "softdrop_categories": ["zero", "negative_finite"],
            "indicator_scale": 1.0, "tail_clipping": False, "n_dropped_source": 0, "n_dropped_target": 0,
            "normalization": "global_all_selected_source_weights;uniform_all_selected_target_events",
            "geometry_cache_bytes": sum(projection.nbytes for projection in self._geometry),
        }

    def metadata(self):
        """Return JSON-safe construction provenance without exposing mutable state."""
        from copy import deepcopy
        return deepcopy(self._metadata)

    def score(self, weights):
        """Return a JSON-safe score and category diagnostics; lower W1 is better."""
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
        categories = {
            name: {
                "source_count": int(mask.sum()),
                "source_unweighted_fraction": float(mask.mean()),
                "source_weighted_fraction": float(normalized[mask].sum()),
                "target_count": int(self._target_categories[name].sum()),
                "target_fraction": float(self._target_categories[name].mean()),
            }
            for name, mask in self._source_categories.items()
        }
        distance = float(distances.mean())
        return {
            "score": distance, "projected_w1": distance,
            "projection_quantiles": {key: float(value) for key, value in zip(
                ("min", "p25", "median", "p75", "max"),
                np.percentile(distances, (0, 25, 50, 75, 100)))},
            "per_projection": distances.tolist(),
            "features": list(OBSERVABLE_NAMES), "representation_features": list(self.representation_features),
            "n_source": self.n_source, "n_target": self.n_target,
            "n_dropped_source": 0, "n_dropped_target": 0,
            "projections": self.projections, "projection_seed": self.seed,
            "ess_fraction": float(1 / (self.n_source * np.square(normalized).sum())),
            "category_fractions": categories,
        }

    __call__ = score
