"""Five-iteration OmniFold with warm-started PFNs and fresh Adam fits."""
from __future__ import annotations

import copy
import json
import numpy as np
import torch
from torch.nn import functional as F

from ..models import make_model
from .common import (atomic_json, atomic_torch, cpu_state, domain_weights, event_indices,
                     export_weights, mean_one, microbatches, mixed_dataset, model_batch,
                     restore_rng, subset)


def train(run):
    c, out, device = run.config, run.out, run.device
    datasets = {}
    for split in ('train', 'val', 'test'):
        cap = c['max_' + split + '_events']
        offset = {'train': 201, 'val': 101, 'test': 301}[split]
        for domain, sample in (('source', c['sample']), ('target', c['target'])):
            for level in (('gen', 'sim') if domain == 'source' else ('sim',)):
                dataset = run.dataset(sample, split, level)
                datasets[domain, split, level] = subset(dataset, cap, c['seed'] + offset + (domain == 'target'))
        if not np.array_equal(event_indices(datasets['source', split, 'gen']), event_indices(datasets['source', split, 'sim'])):
            raise ValueError('Source generator and detector pairs differ')
    models = {stage: make_model(c, stage).to(device) for stage in ('step1', 'step2')}
    phases = [(iteration, stage) for iteration in range(1, c['iterations'] + 1) for stage in ('step1', 'step2')]
    state = run.load()
    if state is None:
        state = dict(phase_index=0, active=None, histories=[], pulled=None,
                     prior={split: np.ones(len(datasets['source', split, 'gen']), dtype=np.float64)
                            for split in ('train', 'val', 'test')})
    else:
        for stage, model in models.items():
            model.load_state_dict(state['models'][stage])
        restore_rng(state['rng'])

    def save():
        state['models'] = {stage: cpu_state(model) for stage, model in models.items()}
        run.save(state)

    save()
    while state['phase_index'] < len(phases):
        iteration, stage = phases[state['phase_index']]
        model = models[stage]
        if state['active'] is None:
            state['active'] = dict(epoch=0, stale=0, best_loss=None, best_model=None, optimizer=None,
                                   history=[], fit_complete=False, step=0, partial_loss=0.)
            save()
        active = state['active']
        negative = {s: datasets['source', s, 'sim' if stage == 'step1' else 'gen'] for s in ('train', 'val')}
        positive = {s: datasets['target', s, 'sim'] if stage == 'step1' else negative[s] for s in ('train', 'val')}
        nw = {s: state['prior'][s] if stage == 'step1' else np.ones(len(negative[s])) for s in ('train', 'val')}
        pw = {s: np.ones(len(positive[s])) if stage == 'step1' else state['pulled'][s] for s in ('train', 'val')}
        optimizer = torch.optim.Adam(model.parameters(), lr=c['lr'], weight_decay=0., eps=1e-7)
        if active['optimizer'] is not None:
            optimizer.load_state_dict(active['optimizer'])
        while not active['fit_complete']:
            if run.stopping():
                save(); return run.stopped(iteration=iteration, stage=stage, epoch=active['epoch'])
            epoch = active['epoch'] + 1
            epoch_seed = c['seed'] + state['phase_index'] * 1000003 + epoch * 1009
            weighted = c['experiment'] == 'h1'
            mixed = mixed_dataset(negative['train'], positive['train'],
                                  domain_weights(negative['train'], nw['train'], weighted),
                                  domain_weights(positive['train'], pw['train'], weighted))
            batches = run.loader(mixed, shuffle=True, seed=epoch_seed, labeled=True)
            model.train()
            for index, batch in enumerate(batches):
                if index < active['step']:
                    continue
                if c['steps_per_epoch'] and index >= c['steps_per_epoch']:
                    break
                optimizer.zero_grad(set_to_none=True)
                value = 0.
                for micro in microbatches(batch, c['microbatch_size']):
                    logits = model(model_batch(micro, device))
                    loss = (F.binary_cross_entropy_with_logits(logits, micro['label'].to(device), reduction='none')
                            * micro['sample_weight'].to(device)).sum() / len(batch['particles'])
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite OmniFold classifier loss')
                    loss.backward(); value += float(loss.detach())
                optimizer.step()
                active['partial_loss'] += value; active['step'] = index + 1
                if active['step'] % c['checkpoint_every_steps'] == 0 or run.stopping():
                    active['optimizer'] = copy.deepcopy(optimizer.state_dict()); save()
                    run.status('running', iteration=iteration, stage=stage, epoch=epoch, step=active['step'])
                if active['step'] % c['log_every'] == 0:
                    print(json.dumps(dict(iteration=iteration, stage=stage, epoch=epoch, step=active['step'],
                                          train_bce=active['partial_loss'] / active['step'])), flush=True)
                if run.stopping():
                    return run.stopped(iteration=iteration, stage=stage, epoch=epoch, step=active['step'])
            train_bce = active['partial_loss'] / active['step']
            val_bce = run.validation_bce(model, negative['val'], positive['val'], nw['val'], pw['val'])
            if not np.isfinite(val_bce):
                raise FloatingPointError('Nonfinite validation BCE')
            record = dict(iteration=iteration, stage=stage, epoch=epoch, train_bce=train_bce, val_bce=val_bce)
            active['history'].append(record)
            if active['best_loss'] is None or val_bce < active['best_loss']:
                active.update(best_loss=val_bce, best_model=cpu_state(model), stale=0, best_epoch=epoch)
            else:
                active['stale'] += 1
            active.update(epoch=epoch, optimizer=copy.deepcopy(optimizer.state_dict()), step=0, partial_loss=0.,
                          fit_complete=epoch >= c['epochs'] or active['stale'] >= c['patience'])
            save()
            atomic_json(out / 'validation_history.json', state['histories'] + [dict(history=active['history'])])
            run.status('running', **record, best_epoch=active['best_epoch'], best_val_bce=active['best_loss'])
            print(json.dumps(dict(**record, best_epoch=active['best_epoch'], stale=active['stale'])), flush=True)
        model.load_state_dict(active['best_model'])
        destination = out / f'iteration_{iteration:02d}'; destination.mkdir(exist_ok=True)
        atomic_torch(destination / (stage + '_model.pt'), dict(model_state=cpu_state(model), config=c,
                                                            best_epoch=active['best_epoch']))
        exported = {}
        for split in ('train', 'val', 'test'):
            dataset = datasets['source', split, 'sim' if stage == 'step1' else 'gen']
            odds = run.predict(model, dataset, odds=True, batch_size=c['microbatch_size'] or c['batch_size'])
            weights = mean_one(state['prior'][split] * odds if stage == 'step1' else odds)
            exported[split] = weights
            export_weights(destination / (stage + '_' + split + '_weights.npz'), dataset, weights)
        state['pulled' if stage == 'step1' else 'prior'] = exported
        state['histories'].append(dict(iteration=iteration, stage=stage, best_epoch=active['best_epoch'],
                                       best_val_bce=active['best_loss'], history=active['history']))
        state['phase_index'] += 1; state['active'] = None
        save()
        if run.stopping() and state['phase_index'] < len(phases):
            return run.stopped(phase_index=state['phase_index'])
    atomic_torch(out / 'best.pt', dict(model_state=cpu_state(models['step2']), config=c))
    return run.finish(datasets['source', 'test', 'gen'], state['prior']['test'], history=state['histories'],
                      train_events=len(datasets['source', 'train', 'gen']))
