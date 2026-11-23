"""Non-saturating reweighting GAN with alternating Adam and EMA selection."""
from __future__ import annotations

import json
import numpy as np
import torch
from torch.nn import functional as F

from ..models import make_model
from ..validation import make_validation, ranking_fit_positions, validation_positions
from .common import (GeneratorEMA, atomic_json, atomic_torch, batch_nominal, check_weights,
                     cpu_state, endless, mean_one, model_batch, nominal_weights, restore_rng,
                     rng_state, seed_all, subset)


def normalized_weights(weights):
    scaled = weights / weights.detach().max()
    return scaled / scaled.mean()


def discriminator_loss(real_logits, sim_logits, weights, real_weights=None):
    check_weights(weights)
    dtype = torch.promote_types(torch.promote_types(real_logits.dtype, sim_logits.dtype), weights.dtype)
    if real_weights is not None:
        dtype = torch.promote_types(dtype, real_weights.dtype)
    source = normalized_weights(weights.detach().to(dtype))
    real = F.softplus(-real_logits.to(dtype))
    if real_weights is not None:
        real = real * normalized_weights(real_weights.detach().to(dtype))
    return .5 * (real.mean() + (source * F.softplus(sim_logits.to(dtype))).mean())


def generator_loss(logits, weights):
    check_weights(weights)
    return (normalized_weights(weights.double()) * (.5 * F.softplus(-logits.detach().double()))).mean()


def _retained(records, count):
    ordered = sorted(records, key=lambda row: (row['swd_score'], row['source_events_seen'], row['id']))
    best = {}
    for record in ordered:
        best.setdefault(record['variant'], record)
    return list({row['id']: row for row in ordered[:count] + list(best.values())}.values())


def train(run):
    c, out, device = run.config, run.out, run.device
    generator, discriminator = (make_model(c, role).to(device) for role in ('generator', 'discriminator'))
    go = torch.optim.Adam(generator.parameters(), lr=c['gen_lr'], betas=(c['beta1'], c['beta2']))
    do = torch.optim.Adam(discriminator.parameters(), lr=c['critic_lr'], betas=(c['beta1'], c['beta2']))
    bank = {f'ema_{h:g}': GeneratorEMA(generator, h) for h in c['ema_half_lives']}
    paired = run.backend.PairedJetDataset(c['processed_dir'], c['sample'], 'train', max_particles=None)
    source = subset(paired, c['max_train_events'], c['seed'] + 201)
    target = subset(run.dataset(c['target'], 'train', 'sim'), c['max_train_events'], c['seed'] + 202)
    val_gen, val_sim, val_target = (run.dataset(name, 'val', level) for name, level in
                                  ((c['sample'], 'gen'), (c['sample'], 'sim'), (c['target'], 'sim')))
    if not np.array_equal(val_gen.indices, val_sim.indices):
        raise ValueError('Source detector and generator validation pairs differ')
    positions = validation_positions(len(val_gen), c['sample'], 'monitor', c['val_max_events'])
    targets = validation_positions(len(val_target), c['target'], 'monitor', c['val_max_events'])
    monitor = make_validation(c['experiment'], val_sim, val_target, positions, targets, c['projections'])
    atomic_json(out / 'monitor_validation_definition.json', monitor.metadata())
    steps = c['steps_per_epoch'] or len(source) // c['batch_size']
    if steps < 1:
        raise ValueError('Training source must contain at least one full batch')
    epoch_events = steps * c['batch_size']
    state = run.load()
    if state is None:
        state = dict(stage='training', epoch=1, step=0, source_events_seen=0, generator_updates=0,
                     history=[], candidates=[], window=[], best_score=None, best_events=0,
                     next_val=c['val_every_events'], next_save=c['checkpoint_every_events'])
    else:
        generator.load_state_dict(state['generator']); discriminator.load_state_dict(state['discriminator'])
        go.load_state_dict(state['gen_optimizer']); do.load_state_dict(state['critic_optimizer'])
        for name, shadow in bank.items():
            shadow.load_state_dict(state['ema_bank'][name])
    resume_rng = state.get('rng')

    def save():
        state.update(generator=generator.state_dict(), discriminator=discriminator.state_dict(),
                     gen_optimizer=go.state_dict(), critic_optimizer=do.state_dict(),
                     ema_bank={name: shadow.state_dict() for name, shadow in bank.items()})
        run.save(state)

    def validate(epoch, step):
        before = rng_state()
        try:
            rows = []
            for name, model in [('raw', generator)] + [(name, shadow.model) for name, shadow in bank.items()]:
                result = monitor.score(run.predict(model, val_gen, positions=positions))
                identifier = f'e{epoch:03d}_s{step:05d}_{name}'
                filename = f'checkpoints/{identifier}.pt'
                row = dict(id=identifier, checkpoint=filename, epoch=epoch, step=step, variant=name,
                           swd_score=result['score'], ess_fraction=result['ess_fraction'],
                           source_events_seen=state['source_events_seen'])
                atomic_torch(out / filename, dict(generator=cpu_state(model), config=c, candidate=row))
                rows.append(row); state['candidates'].append(row)
                if name == 'raw':
                    state['window'] = (state['window'] + [row])[-c['snapshot_window']:]
            state['candidates'] = _retained(state['candidates'], c['shortlist_size'])
            current = min(row['swd_score'] for row in rows)
            if state['best_score'] is None or current < state['best_score']:
                state.update(best_score=current, best_events=state['source_events_seen'])
            record = dict(epoch=epoch, step=step, source_events_seen=state['source_events_seen'],
                          generator_updates=state['generator_updates'], variants=rows,
                          best_joint_swd=state['best_score'])
            state['history'].append(record)
            atomic_json(out / 'validation_history.json', state['history'])
            print(json.dumps(dict(phase='validation', **record)), flush=True)
        finally:
            restore_rng(before)

    if state['stage'] == 'training':
        if state['step'] == steps:
            state['epoch'] += 1; state['step'] = 0; resume_rng = None
        early = state['history'] and state['source_events_seen'] - state['best_events'] >= c['patience_epochs'] * epoch_events
        while state['epoch'] <= c['epochs'] and not early:
            epoch = state['epoch']
            seed_all(c['seed'] + epoch * 100003)
            sb = endless(run.loader(source, shuffle=True, drop_last=True, paired=True, seed=c['seed'] + epoch * 2))
            tb = endless(run.loader(target, shuffle=True, drop_last=True, seed=c['seed'] + epoch * 2 + 1))
            for _ in range(state['step']):
                next(sb); next(tb)
            if resume_rng is not None:
                restore_rng(resume_rng); resume_rng = None
            for step in range(state['step'] + 1, steps + 1):
                paired_batch, real = next(sb), next(tb)
                generator.eval(); discriminator.train()
                go.zero_grad(set_to_none=True); do.zero_grad(set_to_none=True)
                with torch.no_grad():
                    weights = generator(model_batch(paired_batch['gen'], device))
                nominal = batch_nominal(paired_batch['gen'], device)
                if nominal is not None:
                    weights = weights * nominal
                sim_score = discriminator(model_batch(paired_batch['sim'], device))
                data_score = discriminator(model_batch(real, device))
                dl = discriminator_loss(data_score, sim_score, weights, batch_nominal(real, device))
                dl.backward(); do.step()
                if (step - 1) % c['generator_every'] == 0:
                    generator.train(); discriminator.eval()
                    weights = generator(model_batch(paired_batch['gen'], device))
                    if nominal is not None:
                        weights = weights * nominal
                    with torch.no_grad():
                        sim_score = discriminator(model_batch(paired_batch['sim'], device))
                    gl = generator_loss(sim_score, weights)
                    gl.backward(); go.step()
                    state['generator_updates'] += 1
                    for shadow in bank.values():
                        shadow.update(generator)
                state['step'] = step
                state['source_events_seen'] += c['batch_size']
                if step == 1 or step % c['log_every'] == 0:
                    print(json.dumps(dict(phase='train', epoch=epoch, step=step, steps=steps,
                                          discriminator=float(dl.detach()), source_events_seen=state['source_events_seen'])), flush=True)
                if state['source_events_seen'] >= state['next_val'] or step == steps:
                    validate(epoch, step)
                    while state['next_val'] <= state['source_events_seen']:
                        state['next_val'] += c['val_every_events']
                    early = state['source_events_seen'] - state['best_events'] >= c['patience_epochs'] * epoch_events
                if state['source_events_seen'] >= state['next_save'] or step == steps or run.stopping() or early:
                    while state['next_save'] <= state['source_events_seen']:
                        state['next_save'] += c['checkpoint_every_events']
                    save()
                    keep = {row['checkpoint'] for row in state['candidates'] + state['window']}
                    for path in (out / 'checkpoints').glob('*.pt'):
                        if str(path.relative_to(out)) not in keep:
                            path.unlink()
                    run.status('running', epoch=epoch, step=step, best_joint_swd=state['best_score'])
                if run.stopping():
                    return run.stopped(epoch=epoch, step=step)
                if early:
                    break
            if not early:
                state['epoch'] += 1; state['step'] = 0
        if not state['candidates']:
            raise RuntimeError('Training produced no validation checkpoint')
        candidates = list(state['candidates'])
        if len(state['window']) > 1:
            candidates.append(dict(id='raw_snapshot_average', variant='snapshot_average',
                                   checkpoints=[row['checkpoint'] for row in state['window']]))
        state.update(stage='ranking', final_candidates=candidates, ranking=[])
        atomic_json(out / 'shortlist.json', dict(candidates=candidates))
        save()

    if state['stage'] == 'ranking':
        cap = min(c['val_max_events'], len(val_gen) // 2, len(val_target) // 2)
        rp = validation_positions(len(val_gen), c['sample'], 'rank', cap)
        rt = validation_positions(len(val_target), c['target'], 'rank', cap)
        fit = ranking_fit_positions(rp)
        fit_offsets = np.searchsorted(rp, fit)
        ranker = make_validation(c['experiment'], val_sim, val_target, rp, rt, c['projections'])
        atomic_json(out / 'ranking_validation_definition.json', ranker.metadata())
        normalizer_weights = nominal_weights(val_gen)[fit]
        for candidate in state['final_candidates'][len(state['ranking']):]:
            components = candidate.get('checkpoints', [candidate.get('checkpoint')])
            combined, means = None, []
            for filename in components:
                generator.load_state_dict(torch.load(out / filename, map_location=device, weights_only=False)['generator'])
                values = run.predict(generator, val_gen, positions=rp)
                mean = float(np.average(values[fit_offsets], weights=normalizer_weights))
                if not np.isfinite(mean) or mean <= 0:
                    raise FloatingPointError('Invalid snapshot normalization')
                means.append(mean)
                current = values / mean
                combined = current if combined is None else combined + current
            combined /= len(components)
            result = ranker.score(combined)
            state['ranking'].append(dict(candidate=candidate, score=result['score'], ess_fraction=result['ess_fraction'],
                                         components=components, component_means=means))
            save()
            if run.stopping():
                return run.stopped(stage='ranking')
        selected = min(state['ranking'], key=lambda row: (row['score'], -row['ess_fraction'], row['candidate']['id']))
        state.update(stage='export', selected=selected)
        atomic_json(out / 'selection.json', dict(selection_rule='reserved_joint_swd', selected=selected, candidates=state['ranking']))
        save()
    selected = state['selected']
    test = subset(run.dataset(c['sample'], 'test', 'gen'), c['max_test_events'], c['seed'] + 301)
    combined = None
    saved_components = []
    for filename, mean in zip(selected['components'], selected['component_means']):
        parameters = torch.load(out / filename, map_location=device, weights_only=False)['generator']
        generator.load_state_dict(parameters)
        values = run.predict(generator, test) / mean
        combined = values if combined is None else combined + values
        saved_components.append(dict(generator=cpu_state(generator), normalization=mean))
    weights = mean_one(combined / len(selected['components']))
    atomic_torch(out / 'best.pt', dict(config=c, components=saved_components, selection=selected))
    state['stage'] = 'complete'; save()
    return run.finish(test, weights, selected=selected, best_joint_swd=state['best_score'],
                      history=state['history'], train_events=len(source), target_train_events=len(target))
