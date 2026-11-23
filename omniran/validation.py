"""Disjoint monitoring and reserved joint-Wasserstein checkpoint selection."""
from __future__ import annotations

import numpy as np


def validation_positions(length, sample, role, maximum=32768, seed=12345):
    if role not in {'monitor', 'rank'} or length < 4 or maximum < 0:
        raise ValueError('Invalid validation partition request')
    order = np.random.default_rng(seed + sum(sample.encode('utf-8'))).permutation(length)
    pool = order[:length // 2] if role == 'monitor' else order[length // 2:]
    if maximum:
        pool = pool[:maximum]
    return np.sort(pool)


def ranking_fit_positions(pool, seed=12346):
    pool = np.asarray(pool, dtype=np.int64)
    if len(pool) < 12:
        raise ValueError('Ranking requires at least twelve validation events per domain')
    order = np.random.default_rng(seed).permutation(pool)
    return np.sort(order[:len(pool) // 2])


def make_validation(experiment, source, target, source_positions, target_positions, projections=256, seed=12345):
    if experiment == 'leading_jet':
        from ._validation_jets import HolisticValidation
    elif experiment == 'yukawa':
        from ._validation_yukawa import HolisticValidation
    elif experiment == 'h1':
        from ._validation_h1 import HolisticValidation
    else:
        raise ValueError('Unknown experiment')
    return HolisticValidation(source, target, source_positions, target_positions, projections, seed)
