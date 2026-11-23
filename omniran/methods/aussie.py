"""Single-pass Aussie: frozen detector classifier and MLC gradient stationarity."""
from __future__ import annotations

import copy
import json
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from ..models import make_model
from ..validation import make_validation, validation_positions
from .common import (atomic_json, atomic_torch, cpu_state, labeled_collate, mean_one,
                     microbatches, mixed_dataset, model_batch, restore_rng, rng_state, subset)

def _regression_loss(log_truth_weight, reco_log_ratio):
    """Upstream MLC stationarity functional, not a loss to minimize directly."""
    z, x = log_truth_weight.double(), reco_log_ratio.double()
    value = (-z.exp() * x - (1.0 - x.exp())) / 2.0
    if not torch.isfinite(value).all():
        raise FloatingPointError("Nonfinite AUSSIE MLC functional; weights are not clipped")
    return value



def _paired_microbatches(batch, size):
    for gen, sim in zip(microbatches(batch["gen"], size),
                        microbatches(batch["sim"], size)):
        yield {"gen": gen, "sim": sim}



def aussie_step(unfolder, classifier, batch, device, microbatch_size, *, backward=True):
    """Exact two-pass microbatch evaluation of the upstream gradient L1 norm.

    First sum classifier gradients over the entire effective batch, then take
    their signs. A second pass differentiates the sign-weighted gradient sum
    with respect to unfolder parameters. This is the derivative of the norm
    of the full-batch mean; averaging per-microbatch norms would be different.
    Replaying RNG preserves stochastic unfolder evaluations between passes.
    No classifier optimizer step or classifier .grad accumulation occurs.
    """
    classifier.eval()
    all_parameters = tuple(classifier.parameters())
    parameters = tuple(p for p in all_parameters if p.requires_grad and p.numel())
    n_parameters = sum(p.numel() for p in all_parameters)
    if not n_parameters:
        raise ValueError("AUSSIE requires differentiable classifier parameters held fixed in value")
    count = len(batch["gen"]["particles"])
    gradients = [torch.zeros_like(p) for p in parameters]
    before = rng_state()
    for micro in _paired_microbatches(batch, microbatch_size):
        with torch.no_grad():
            z = unfolder(model_batch(micro["gen"], device))
        with torch.enable_grad():
            x = classifier(model_batch(micro["sim"], device))
            loss = _regression_loss(z, x).sum() / count
            current = torch.autograd.grad(loss, parameters, allow_unused=True)
        for destination, value in zip(gradients, current):
            if value is not None:
                destination.add_(value.detach())
    after = rng_state()
    result = sum(g.double().abs().sum() for g in gradients) * (1000.0 / n_parameters)
    if not torch.isfinite(result):
        raise FloatingPointError("Nonfinite AUSSIE classifier gradient norm")
    if backward:
        signs = [g.sign() * (1000.0 / n_parameters) for g in gradients]
        trainable = tuple(p for p in unfolder.parameters() if p.requires_grad)
        restore_rng(before)
        try:
            for micro in _paired_microbatches(batch, microbatch_size):
                z = unfolder(model_batch(micro["gen"], device))
                x = classifier(model_batch(micro["sim"], device))
                loss = _regression_loss(z, x).sum() / count
                current = torch.autograd.grad(loss, parameters, create_graph=True, allow_unused=True)
                surrogate = sum((value * sign).sum() for value, sign in zip(current, signs)
                                if value is not None)
                updates = torch.autograd.grad(surrogate, trainable, allow_unused=True)
                for parameter, update in zip(trainable, updates):
                    if update is not None:
                        if parameter.grad is None:
                            parameter.grad = update.detach().clone()
                        else:
                            parameter.grad.add_(update.detach())
        finally:
            restore_rng(after)
    return float(result.detach())



def classifier_step(model, batch, device, microbatch_size):
    """Upstream classifier BCE uses an equal mean for each domain in a batch."""
    labels = batch["label"]
    negative, positive = int((labels == 0).sum()), int((labels == 1).sum())
    if not negative or not positive:
        raise ValueError("AUSSIE classifier batch must contain both domains")
    result = 0.0
    for micro in microbatches(batch, microbatch_size):
        logits = model(model_batch(micro, device))
        target = micro["label"].to(device)
        coefficients = torch.where(target == 0, 0.5 / negative, 0.5 / positive)
        loss = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * coefficients).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite classifier BCE")
        loss.backward()
        result += float(loss.detach())
    return result



class MixedSourceBatchSampler:
    """Source indices after the upstream mixed-domain batch is filtered.

    The target rows do not enter AutoDiffUnfolder's loss, so their particles
    need not be loaded here. Random mixed batches and their variable source
    counts are retained. The final incomplete mixed batch is dropped, as in
    the upstream training DataLoader.
    """
    def __init__(self, source_count, target_count, batch_size, seed):
        order = torch.randperm(source_count + target_count, generator=torch.Generator().manual_seed(seed))
        self.batches = []
        for begin in range(0, len(order) - batch_size + 1, batch_size):
            current = order[begin:begin + batch_size]
            current = current[current < source_count]
            if len(current):
                self.batches.append(current.tolist())

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches)




def train(run):
    from schedulefree import AdamWScheduleFree

    c, out, device = run.config, run.out, run.device
    models = {role: make_model(c, role).to(device) for role in ('classifier', 'unfolder')}
    state = run.load()
    if state is None:
        state = dict(stage='classifier', epoch=1, step=0, partial_loss=0., optimizer=None,
                     best_loss=None, stale=0, history=[], shortlist=[])
    else:
        for role, model in models.items():
            model.load_state_dict(state['models'][role])
    paired = subset(run.backend.PairedJetDataset(c['processed_dir'], c['sample'], 'train', max_particles=None),
                    c['max_train_events'], c['seed'] + 201)
    source = subset(run.dataset(c['sample'], 'train', 'sim'), c['max_train_events'], c['seed'] + 201)
    target = subset(run.dataset(c['target'], 'train', 'sim'), c['max_train_events'], c['seed'] + 202)
    val_gen, val_sim, val_target = (run.dataset(name, 'val', level) for name, level in
                                  ((c['sample'], 'gen'), (c['sample'], 'sim'), (c['target'], 'sim')))
    if not np.array_equal(val_gen.indices, val_sim.indices):
        raise ValueError('Source validation pairs differ')
    cap = min(c['val_max_events'], c['max_val_events']) if c['max_val_events'] else c['val_max_events']
    monitors, vp, tp = {}, {}, {}
    for role in ('monitor', 'rank'):
        vp[role] = validation_positions(len(val_gen), c['sample'], role, cap)
        tp[role] = validation_positions(len(val_target), c['target'], role, cap)
        monitors[role] = make_validation(c['experiment'], val_sim, val_target, vp[role], tp[role], c['projections'])
        atomic_json(out / (role + '_validation_definition.json'), monitors[role].metadata())
    cls_source = Subset(val_sim, vp['monitor'].tolist())
    cls_target = Subset(val_target, tp['monitor'].tolist())
    mixed = mixed_dataset(source, target, np.ones(len(source)), np.ones(len(target)))
    if c['resume']:
        restore_rng(state['rng'])

    def save(optimizer=None):
        if optimizer is not None:
            state['optimizer'] = copy.deepcopy(optimizer.state_dict())
        state['models'] = {role: cpu_state(model) for role, model in models.items()}
        run.save(state)

    save()
    while state['stage'] in ('classifier', 'unfolder'):
        stage = state['stage']; model = models[stage]
        optimizer = AdamWScheduleFree(model.parameters(),
            lr=c['classifier_lr'] if stage == 'classifier' else c['unfolder_lr'],
            betas=(.9, .999) if stage == 'classifier' else (.98, .999),
            warmup_steps=c['warmup_steps'], weight_decay=0.)
        if state['optimizer'] is not None:
            optimizer.load_state_dict(state['optimizer'])
        while state['epoch'] <= c['epochs'] and state['stale'] < c['patience']:
            model.train(); optimizer.train()
            epoch = state['epoch']
            seed = c['seed'] + (1000003 if stage == 'unfolder' else 0) + epoch * 1009
            if stage == 'classifier':
                batches = DataLoader(mixed, batch_size=c['classifier_batch_size'], shuffle=True,
                    generator=torch.Generator().manual_seed(seed), num_workers=c['num_workers'],
                    collate_fn=partial(labeled_collate, collate=run.backend.jet_collate),
                    drop_last=True, pin_memory=device.type == 'cuda')
            else:
                batches = DataLoader(paired,
                    batch_sampler=MixedSourceBatchSampler(len(paired), len(target), c['batch_size'], seed),
                    generator=torch.Generator().manual_seed(seed), num_workers=c['num_workers'],
                    collate_fn=run.backend.paired_collate, pin_memory=device.type == 'cuda')
            if not len(batches):
                raise ValueError('Effective mixed batch exceeds training population')
            for index, batch in enumerate(batches):
                if index < state['step']:
                    continue
                if c['steps_per_epoch'] and index >= c['steps_per_epoch']:
                    break
                if run.stopping():
                    save(optimizer); return run.stopped(stage=stage, epoch=epoch, step=state['step'])
                optimizer.zero_grad(set_to_none=True)
                if stage == 'classifier':
                    value = classifier_step(model, batch, device, c['microbatch_size'])
                else:
                    value = aussie_step(model, models['classifier'], batch, device, c['microbatch_size'])
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError('Nonfinite optimizer gradient')
                optimizer.step()
                state['step'] = index + 1; state['partial_loss'] += value
                if state['step'] % c['checkpoint_every_steps'] == 0 or run.stopping():
                    save(optimizer); run.status('running', stage=stage, epoch=epoch, step=state['step'])
                if state['step'] % c['log_every'] == 0:
                    print(json.dumps(dict(stage=stage, epoch=epoch, step=state['step'],
                                          train_loss=state['partial_loss'] / state['step'])), flush=True)
            if run.stopping():
                save(optimizer); return run.stopped(stage=stage, epoch=epoch)
            model.eval(); optimizer.eval()
            if stage == 'classifier':
                score = run.validation_bce(model, cls_source, cls_target, np.ones(len(cls_source)), np.ones(len(cls_target)))
                details = dict(val_bce=score)
            else:
                weights = run.predict(model, val_gen, positions=vp['monitor'], odds=True,
                                      batch_size=c['microbatch_size'] or c['batch_size'])
                result = monitors['monitor'].score(weights)
                score = result['score']; details = dict(val_joint_swd=score, val_ess_fraction=result['ess_fraction'])
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite validation score')
            record = dict(stage=stage, epoch=epoch, train_loss=state['partial_loss'] / state['step'], **details)
            if state['best_loss'] is None or score < state['best_loss']:
                state.update(best_loss=score, stale=0, best_epoch=epoch)
                if stage == 'classifier':
                    atomic_torch(out / 'classifier_best.pt', dict(model_state=cpu_state(model), config=c, epoch=epoch))
            else:
                state['stale'] += 1
            if stage == 'unfolder':
                ordered = sorted(state['shortlist'], key=lambda row: (row['monitor_joint_swd'], row['epoch']))
                if len(ordered) < c['shortlist_size'] or score < ordered[-1]['monitor_joint_swd']:
                    filename = f'checkpoints/unfolder_epoch_{epoch:04d}.pt'
                    atomic_torch(out / filename, dict(model_state=cpu_state(model), config=c, epoch=epoch))
                    ordered.append(dict(path=filename, epoch=epoch, monitor_joint_swd=score))
                    state['shortlist'] = sorted(ordered, key=lambda row: (row['monitor_joint_swd'], row['epoch']))[:c['shortlist_size']]
                    atomic_json(out / 'shortlist.json', dict(candidates=state['shortlist']))
            state['history'].append(record)
            atomic_json(out / 'validation_history.json', state['history'])
            print(json.dumps(record), flush=True)
            optimizer.train()
            state.update(epoch=epoch + 1, step=0, partial_loss=0.)
            save(optimizer); run.status('running', stage=stage, last_validation=record)
            if run.stopping():
                return run.stopped(stage=stage, epoch=state['epoch'])
        if stage == 'classifier':
            saved = torch.load(out / 'classifier_best.pt', map_location=device, weights_only=False)
            models['classifier'].load_state_dict(saved['model_state']); models['classifier'].eval()
            for parameter in models['classifier'].parameters():
                parameter.grad = None
            state.update(stage='unfolder', epoch=1, step=0, partial_loss=0., optimizer=None, best_loss=None, stale=0)
        else:
            state.update(stage='ranking', optimizer=None, ranking=[])
        save()
        if run.stopping():
            return run.stopped(stage=state['stage'])
    if state['stage'] == 'ranking':
        for candidate in state['shortlist'][len(state['ranking']):]:
            saved = torch.load(out / candidate['path'], map_location=device, weights_only=False)
            models['unfolder'].load_state_dict(saved['model_state'])
            weights = run.predict(models['unfolder'], val_gen, positions=vp['rank'], odds=True,
                                  batch_size=c['microbatch_size'] or c['batch_size'])
            result = monitors['rank'].score(weights)
            state['ranking'].append(dict(**candidate, ranking_joint_swd=result['score'], ranking_ess_fraction=result['ess_fraction']))
            save()
            if run.stopping():
                return run.stopped(stage='ranking')
        selected = min(state['ranking'], key=lambda row: (row['ranking_joint_swd'], -row['ranking_ess_fraction'], row['epoch']))
        state.update(stage='export', selected=selected)
        atomic_json(out / 'selection.json', dict(selection_rule='reserved_joint_swd', selected=selected, candidates=state['ranking']))
        save()
    selected = state['selected']
    saved = torch.load(out / selected['path'], map_location=device, weights_only=False)
    models['unfolder'].load_state_dict(saved['model_state'])
    test = subset(run.dataset(c['sample'], 'test', 'gen'), c['max_test_events'], c['seed'] + 301)
    weights = mean_one(run.predict(models['unfolder'], test, odds=True, batch_size=c['microbatch_size'] or c['batch_size']))
    atomic_torch(out / 'best.pt', dict(model_state=cpu_state(models['unfolder']), config=c))
    state['stage'] = 'complete'; save()
    return run.finish(test, weights, selected=selected, history=state['history'], train_events=len(paired))
