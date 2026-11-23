"""Portable entry point for the three paper training recipes."""
from __future__ import annotations

import json
import math
import numpy as np
from pathlib import Path
import torch

from .data import get_backend
from .methods.common import Run, event_indices, mean_one, seed_all, subset


def defaults(experiment, method):
    if experiment not in {'leading_jet', 'yukawa', 'h1'} or method not in {'omniran', 'omnifold', 'aussie'}:
        raise ValueError('Unknown experiment or method')
    if experiment == 'h1' and method == 'aussie':
        raise ValueError('Aussie is not part of the H1 paper benchmark')
    config = dict(experiment=experiment, method=method, seed=17, device='auto', num_workers=4,
                  num_threads=4, resume=False, max_wall_seconds=0., epochs=100, patience=10,
                  steps_per_epoch=0, max_train_events=None, max_val_events=None, max_test_events=None,
                  eval_batch_size=256, microbatch_size=0, checkpoint_every_steps=250, log_every=100,
                  phi_sizes=[100, 100, 256], f_sizes=[100, 100, 100],
                  sample='Pythia26' if experiment == 'leading_jet' else 'source',
                  target='Herwig' if experiment == 'leading_jet' else 'target')
    if method == 'omniran':
        config.update(batch_size=128, gen_lr=1e-4, critic_lr=1e-4, beta1=.9, beta2=.999,
                      generator_every=5, ema_half_lives=[100., 500., 2000.],
                      val_max_events=32768, projections=256, val_every_events=250000,
                      checkpoint_every_events=250000, patience_epochs=10., shortlist_size=4,
                      snapshot_window=5, log_every=500)
    elif method == 'omnifold':
        config.update(batch_size=500, lr=.001, iterations=5)
    else:
        config.update(batch_size=2048 if experiment == 'yukawa' else 256, classifier_batch_size=256,
                      microbatch_size=256, classifier_lr=.001, unfolder_lr=.001 if experiment == 'yukawa' else .005,
                      warmup_steps=5000, val_max_events=32768, projections=256, shortlist_size=5)
    return config


def train(config):
    """Train or resume one experiment/method/seed; return its saved summary.

    ``processed_dir`` is a prepared cache and ``output_dir`` is a fresh run
    directory. A signal or ``max_wall_seconds`` stop returns exit_code=75.
    Existing runs require ``resume=True`` and unchanged scientific settings.
    """
    settings = defaults(config['experiment'], config['method'])
    unknown = set(config) - set(settings) - {'processed_dir', 'output_dir'}
    if unknown:
        raise ValueError('Unknown training settings: ' + ', '.join(sorted(unknown)))
    settings.update(config)
    for name in ('processed_dir', 'output_dir'):
        if name not in settings:
            raise ValueError('Missing ' + name)
        settings[name] = str(Path(settings[name]).expanduser().resolve())
    for name in ('batch_size', 'epochs', 'patience', 'eval_batch_size', 'num_threads', 'log_every', 'checkpoint_every_steps'):
        if settings[name] < 1:
            raise ValueError(name + ' must be positive')
    for name in ('num_workers', 'steps_per_epoch', 'microbatch_size', 'max_wall_seconds'):
        if not math.isfinite(settings[name]) or settings[name] < 0:
            raise ValueError(name + ' must be finite and nonnegative')
    for name in ('max_train_events', 'max_val_events', 'max_test_events'):
        if settings[name] is not None and settings[name] < 1:
            raise ValueError(name + ' must be positive or null')
    method = settings['method']
    positive = {'omniran': ('gen_lr', 'critic_lr', 'generator_every', 'val_every_events', 'checkpoint_every_events',
                            'patience_epochs', 'shortlist_size', 'snapshot_window', 'val_max_events', 'projections'),
                'omnifold': ('lr', 'iterations'),
                'aussie': ('classifier_lr', 'unfolder_lr', 'classifier_batch_size', 'shortlist_size', 'val_max_events', 'projections')}[method]
    if any(not math.isfinite(settings[name]) or settings[name] <= 0 for name in positive):
        raise ValueError('Learning rates, cadences and validation sizes must be finite and positive')
    if method == 'omniran':
        if any(not math.isfinite(h) or h <= 0 for h in settings['ema_half_lives']):
            raise ValueError('EMA half-lives must be finite and positive')
        if len(set(settings['ema_half_lives'])) != len(settings['ema_half_lives']):
            raise ValueError('Duplicate EMA half-lives')
    torch.set_num_threads(settings['num_threads'])
    seed_all(settings['seed'])
    from .methods import omniran, omnifold, aussie
    implementation = {'omniran': omniran, 'omnifold': omnifold, 'aussie': aussie}[method]
    with Run(settings, get_backend(settings['experiment'])) as run:
        summary_path = run.out / 'training_summary.json'
        if settings['resume'] and summary_path.exists():
            run.load()
            summary = json.loads(summary_path.read_text())
            test = subset(run.dataset(settings['sample'], 'test', 'gen'), settings['max_test_events'], settings['seed'] + 301)
            with np.load(run.out / 'weights.npz') as saved:
                ids, weights = saved['event_index'], saved['weights']
                if not np.array_equal(ids, np.sort(event_indices(test))) or weights.shape != ids.shape:
                    raise ValueError('Completed weights disagree with the test split')
                mean_one(weights)
            if summary.get('status') != 'complete':
                raise ValueError('Existing summary is not complete')
            return summary
        return implementation.train(run)
