"""Shared checkpointing, event weights and classifier minibatches."""
from __future__ import annotations

import copy
import json
import os
import random
import signal
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def model_batch(batch, device):
    return {key: batch[key].to(device, non_blocking=True) for key in ('particles', 'mask', 'global') if key in batch}


def mean_one(weights):
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or not len(weights) or not np.isfinite(weights).all() or (weights < 0).any() or weights.max() <= 0:
        raise FloatingPointError('Weights must be finite nonnegative vectors with positive mass')
    result = weights / weights.max()
    return result / result.mean()


def check_weights(weights):
    values = weights.detach()
    if not torch.isfinite(values).all() or (values < 0).any() or not (values > 0).any():
        raise FloatingPointError('Weights must be finite and nonnegative with positive mass')


def ess(weights):
    weights = mean_one(weights)
    return float(weights.sum() ** 2 / np.dot(weights, weights))


def event_indices(dataset):
    if isinstance(dataset, Subset):
        return event_indices(dataset.dataset)[np.asarray(dataset.indices)]
    return np.asarray(dataset.indices, dtype=np.int64)


def nominal_weights(dataset):
    if isinstance(dataset, Subset):
        return nominal_weights(dataset.dataset)[np.asarray(dataset.indices)]
    if not hasattr(dataset, 'nominal_weights'):
        return np.ones(len(dataset), dtype=np.float64)
    result = np.asarray(dataset.nominal_weights[dataset.indices], dtype=np.float64)
    if result.shape != (len(dataset),) or not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError('Nominal MC weights must be finite, positive and aligned')
    return result


def domain_weights(dataset, ratios, weighted):
    if not weighted:
        return ratios
    nominal = nominal_weights(dataset)
    ratios = mean_one(ratios)
    return mean_one((nominal / nominal.max()) * (ratios / ratios.max()))


def batch_nominal(batch, device):
    if 'nominal_weight' not in batch:
        return None
    values = batch['nominal_weight'].detach().to(device=device, dtype=torch.float64)
    if not torch.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Invalid nominal MC weights')
    return values


def export_weights(path, dataset, weights):
    ids = event_indices(dataset)
    weights = np.asarray(weights, dtype=np.float64)
    mean_one(weights)
    if weights.shape != ids.shape or len(np.unique(ids)) != len(ids):
        raise ValueError('Exported weights must uniquely cover their dataset')
    order = np.argsort(ids)
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, event_index=ids[order], weights=weights[order])
    os.replace(temporary, path)


def subset(dataset, cap, seed):
    if cap and len(dataset) > cap:
        positions = np.sort(np.random.default_rng(seed).choice(len(dataset), cap, replace=False))
        return Subset(dataset, positions.tolist())
    return dataset


class LabeledDataset(Dataset):
    def __init__(self, dataset, label, weights):
        self.dataset, self.label = dataset, label
        self.weights = np.asarray(weights, dtype=np.float32)
        if self.weights.shape != (len(dataset),) or not np.isfinite(self.weights).all() or (self.weights < 0).any():
            raise ValueError('Invalid classifier weights')

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, position):
        item = dict(self.dataset[position])
        item['label'] = torch.tensor(float(self.label))
        item['sample_weight'] = torch.tensor(float(self.weights[position]))
        return item


def labeled_collate(items, collate):
    result = collate(items)
    result['label'] = torch.stack([item['label'] for item in items])
    result['sample_weight'] = torch.stack([item['sample_weight'] for item in items])
    return result


def mixed_dataset(negative, positive, nw, pw):
    nw = np.asarray(nw) * (len(positive) / len(negative))
    return ConcatDataset([LabeledDataset(negative, 0, nw), LabeledDataset(positive, 1, pw)])


def microbatches(batch, size):
    count = len(batch['particles'])
    for start in range(0, count, size or count):
        yield {key: value[start:start + (size or count)] for key, value in batch.items() if isinstance(value, torch.Tensor)}


def endless(loader):
    if not len(loader):
        raise ValueError('Training batch size exceeds the available events')
    while True:
        yield from loader


class Run:
    def __init__(self, config, backend):
        self.config, self.backend = config, backend
        self.out = Path(config['output_dir']); self.out.mkdir(parents=True, exist_ok=True)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if config['device'] == 'auto' else torch.device(config['device'])
        self.started = time.monotonic(); self.previous_elapsed = 0.; self.requested = False
        self.old_handlers = {}

    def __enter__(self):
        for signum in (signal.SIGUSR1, signal.SIGTERM):
            self.old_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, lambda *_: setattr(self, 'requested', True))
        return self

    def __exit__(self, *_):
        for signum, previous in self.old_handlers.items():
            signal.signal(signum, previous)

    def elapsed(self):
        return self.previous_elapsed + time.monotonic() - self.started

    def stopping(self):
        budget = self.config['max_wall_seconds']
        return self.requested or bool(budget and time.monotonic() - self.started >= budget)

    def load(self):
        path = self.out / 'last.pt'
        if not self.config['resume']:
            if path.exists() or (self.out / 'weights.npz').exists():
                raise FileExistsError('Existing run requires resume=True')
            atomic_json(self.out / 'config.json', self.config)
            return None
        state = torch.load(path, map_location='cpu', weights_only=False)
        operational = {'resume', 'device', 'num_workers', 'num_threads', 'log_every',
                       'max_wall_seconds', 'output_dir', 'checkpoint_every_steps', 'checkpoint_every_events'}
        changed = [key for key in self.config if key not in operational and state['config'].get(key) != self.config[key]]
        if changed:
            raise ValueError('Resume changes scientific settings: ' + ', '.join(changed))
        self.previous_elapsed = state.get('elapsed_training_seconds', 0.)
        atomic_json(self.out / 'config.json', self.config)
        return state

    def save(self, state):
        state['config'] = self.config
        state['rng'] = rng_state()
        state['elapsed_training_seconds'] = self.elapsed()
        atomic_torch(self.out / 'last.pt', state)

    def status(self, status, **extra):
        result = dict(status=status, method=self.config['method'], seed=self.config['seed'],
                      elapsed_training_seconds=self.elapsed(), **extra)
        atomic_json(self.out / 'status.json', result)
        return result

    def stopped(self, **extra):
        self.status('checkpointed', **extra)
        return dict(status='checkpointed', exit_code=75, output_dir=str(self.out))

    def dataset(self, sample, split, level):
        return self.backend.JetDataset(self.config['processed_dir'], sample, split, level, max_particles=None)

    def loader(self, dataset, *, batch_size=None, shuffle=False, seed=0, labeled=False, paired=False, drop_last=False):
        collate = self.backend.paired_collate if paired else self.backend.jet_collate
        if labeled:
            collate = partial(labeled_collate, collate=collate)
        return DataLoader(dataset, batch_size=batch_size or self.config['batch_size'], shuffle=shuffle,
                          generator=torch.Generator().manual_seed(seed),
                          num_workers=self.config['num_workers'], persistent_workers=self.config['num_workers'] > 0,
                          pin_memory=self.device.type == 'cuda', collate_fn=collate, drop_last=drop_last)

    def predict(self, model, dataset, *, positions=None, odds=False, batch_size=None):
        if positions is not None:
            dataset = Subset(dataset, np.asarray(positions).tolist())
        model.eval()
        parts = []
        with torch.no_grad():
            for batch in self.loader(dataset, batch_size=batch_size or self.config['eval_batch_size']):
                parts.append(model(model_batch(batch, self.device)).detach().cpu().numpy().astype(np.float64))
        values = np.concatenate(parts)
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite model prediction')
        if odds:
            with np.errstate(over='raise', invalid='raise'):
                values = np.exp(values)
        mean_one(values) if odds or model.kind == 'generator' else None
        return values

    def validation_bce(self, model, negative, positive, nw, pw, batch_size=None):
        model.eval()
        weighted = self.config['experiment'] == 'h1'
        totals = []
        with torch.no_grad():
            for dataset, label, weights in ((negative, 0, nw), (positive, 1, pw)):
                weights = domain_weights(dataset, weights, weighted)
                total = 0.
                for batch in self.loader(LabeledDataset(dataset, label, weights), labeled=True,
                                         batch_size=batch_size or self.config['microbatch_size'] or self.config['batch_size']):
                    logits = model(model_batch(batch, self.device))
                    loss = F.binary_cross_entropy_with_logits(logits, batch['label'].to(self.device), reduction='none')
                    total += float((loss * batch['sample_weight'].to(self.device)).sum())
                totals.append(total / len(dataset))
        return .5 * sum(totals)

    def finish(self, dataset, weights, **extra):
        export_weights(self.out / 'weights.npz', dataset, weights)
        summary = dict(status='complete', method=self.config['method'], config=self.config,
                       test_events=len(dataset), test_ess_fraction=ess(weights * nominal_weights(dataset)) / len(dataset),
                       weights_npz=str(self.out / 'weights.npz'), elapsed_training_seconds=self.elapsed(), **extra)
        atomic_json(self.out / 'training_summary.json', summary)
        self.status('complete')
        return summary


class GeneratorEMA:
    def __init__(self, model, half_life):
        self.half_life = half_life
        self.decay = 2. ** (-1. / half_life)
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        source = dict(model.named_parameters())
        for name, value in self.model.named_parameters():
            value.lerp_(source[name].detach(), 1. - self.decay)
        self.updates += 1

    def state_dict(self):
        return dict(model=self.model.state_dict(), updates=self.updates, half_life=self.half_life)

    def load_state_dict(self, state):
        if self.half_life != state['half_life']:
            raise ValueError('EMA half-life changed')
        self.model.load_state_dict(state['model']); self.updates = state['updates']
