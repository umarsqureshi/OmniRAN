"""Scientific loss invariants and interruption-safe training on tiny caches."""
import copy
import numpy as np
import pytest
import torch

from omniran.models import make_model
from omniran.training import defaults, train
from omniran.methods.common import Run
from omniran.methods.omniran import discriminator_loss, generator_loss
from omniran.methods.aussie import aussie_step
from omniran.validation import make_validation, validation_positions
from omniran.data import get_backend
from test_data import make_cache


@pytest.fixture(scope='module')
def cache(tmp_path_factory):
    return make_cache(tmp_path_factory.mktemp('training'), 'leading_jet', n_events=520)


def tiny_config(cache, output, method):
    config = dict(experiment='leading_jet', method=method, processed_dir=str(cache), output_dir=str(output),
                  device='cpu', num_workers=0, num_threads=1, epochs=2, steps_per_epoch=3,
                  batch_size=16, eval_batch_size=32, phi_sizes=[8, 8], f_sizes=[8, 8],
                  checkpoint_every_steps=1, log_every=1000)
    if method == 'omnifold':
        config['iterations'] = 2
    else:
        config.update(val_max_events=12, projections=4)
    if method == 'omniran':
        config.update(checkpoint_every_events=16, generator_every=1)
    if method == 'aussie':
        config.update(classifier_batch_size=16, microbatch_size=8, warmup_steps=1)
    return config


@pytest.mark.parametrize('method', ['omniran', 'omnifold', 'aussie'])
def test_mid_epoch_resume_matches_uninterrupted(cache, tmp_path, monkeypatch, method):
    full = tiny_config(cache, tmp_path / 'full', method)
    expected = train(full)
    interrupted = tiny_config(cache, tmp_path / 'interrupted', method)
    original_save = Run.save

    def save_then_interrupt(run, state):
        original_save(run, state)
        progressed = state.get('step', 0) > 0 or (state.get('active') or {}).get('step', 0) > 0
        if progressed:
            run.requested = True

    with monkeypatch.context() as patched:
        patched.setattr(Run, 'save', save_then_interrupt)
        result = train(interrupted)
    assert result['exit_code'] == 75
    resumed = train(dict(interrupted, resume=True))
    with np.load(tmp_path / 'full' / 'weights.npz') as a, np.load(tmp_path / 'interrupted' / 'weights.npz') as b:
        assert np.array_equal(a['event_index'], b['event_index'])
        assert np.array_equal(a['weights'], b['weights'])
    assert expected['history'] == resumed['history']
    completed_again = train(dict(interrupted, resume=True))
    assert completed_again['elapsed_training_seconds'] == resumed['elapsed_training_seconds']


def test_weight_normalization_derivative_and_class_balance():
    weights = torch.tensor([.2, 3., .7], dtype=torch.float64, requires_grad=True)
    sim = torch.tensor([-1., .4, 2.], dtype=torch.float32, requires_grad=True)
    real = torch.tensor([-.3, .2], dtype=torch.float32, requires_grad=True)
    loss = generator_loss(sim, weights)
    reward = .5 * torch.nn.functional.softplus(-sim.detach().double())
    expected = (reward - (weights.detach() * reward).sum() / weights.detach().sum()) / weights.detach().sum()
    gradient, = torch.autograd.grad(loss, weights)
    torch.testing.assert_close(gradient, expected)
    nominal = torch.tensor([.4, 2.], dtype=torch.float64)
    measured = discriminator_loss(real, sim, weights, nominal)
    reference = .5 * ((nominal * torch.nn.functional.softplus(-real.double())).sum() / nominal.sum()
                       + (weights.detach() * torch.nn.functional.softplus(sim.double())).sum() / weights.detach().sum())
    torch.testing.assert_close(measured, reference)
    assert torch.autograd.grad(measured, weights, allow_unused=True)[0] is None


def test_aussie_microbatches_preserve_full_gradient():
    torch.manual_seed(17)
    config = dict(experiment='leading_jet', phi_sizes=[8, 8], f_sizes=[8, 8])
    classifier = make_model(config, 'classifier')
    unfolder = make_model(config, 'unfolder')
    particles = torch.rand(10, 4, 4)
    batch = {'gen': dict(particles=particles, mask=torch.ones(10, 4, dtype=torch.bool)),
             'sim': dict(particles=particles * .9, mask=torch.ones(10, 4, dtype=torch.bool))}
    full = copy.deepcopy(unfolder)
    a = aussie_step(unfolder, classifier, batch, torch.device('cpu'), 3)
    z, x = full(batch['gen']), classifier(batch['sim'])
    functional = (-z.double().exp() * x.double() + x.double().exp() - 1).mean() / 2
    parameters = tuple(classifier.parameters())
    gradients = torch.autograd.grad(functional, parameters, create_graph=True)
    reference = 1000 * sum(g.abs().sum() for g in gradients) / sum(p.numel() for p in parameters)
    reference.backward()
    assert a == pytest.approx(float(reference.detach()), rel=2e-6)
    for p, q in zip(unfolder.parameters(), full.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=2e-5)


def test_h1_swd_respects_nominal_measure(tmp_path):
    cache = make_cache(tmp_path, 'h1', n_events=80)
    backend = get_backend('h1')
    source = backend.JetDataset(cache, 'source', 'val', 'sim')
    target = backend.JetDataset(cache, 'target', 'val', 'sim')
    positions = np.arange(len(source))
    monitor = make_validation('h1', source, target, positions, np.arange(len(target)), projections=4)
    result = monitor.score(np.ones(len(source)))
    expected = np.square(source.nominal_weights[source.indices].sum()) / np.square(source.nominal_weights[source.indices]).sum()
    assert result['ess_fraction'] == pytest.approx(expected / len(source))
    assert result['target_ess_fraction'] < 1
    np.testing.assert_array_equal(np.intersect1d(validation_positions(80, 'source', 'monitor'),
                                                validation_positions(80, 'source', 'rank')), [])


def test_yukawa_recipe_uniform_and_no_h1_aussie():
    config = defaults('yukawa', 'aussie')
    assert config['unfolder_lr'] == .001 and config['batch_size'] == 2048
    assert config['classifier_batch_size'] == 256
    with pytest.raises(ValueError, match='H1'):
        defaults('h1', 'aussie')
