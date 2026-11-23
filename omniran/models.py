"""Paper PFNs: masked constituent sums with scalar or two-class heads."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class ParticleFlowNetwork(nn.Module):
    def __init__(self, experiment='leading_jet', level='sim', head='classifier',
                 phi_sizes=(100, 100, 256), f_sizes=(100, 100, 100)):
        super().__init__()
        if experiment not in {'leading_jet', 'yukawa', 'h1'}:
            raise ValueError('Unknown experiment: ' + experiment)
        if level not in {'sim', 'gen'} or head not in {'classifier', 'generator', 'discriminator'}:
            raise ValueError('Invalid PFN level or head')
        self.experiment, self.level, self.kind = experiment, level, head
        self.phi_sizes, self.f_sizes = tuple(phi_sizes), tuple(f_sizes)
        if not self.phi_sizes or not self.f_sizes or min(*self.phi_sizes, *self.f_sizes) < 1:
            raise ValueError('PFN layer sizes must be positive')
        self.phi = self._layers(4, self.phi_sizes)
        self.event_net = self._layers(self.phi_sizes[-1], self.f_sizes)
        self.head = nn.Linear(self.f_sizes[-1], 2 if head == 'classifier' else 1)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if experiment != 'leading_jet':
            # Match the input-adapter initialization order used for the paper.
            self.phi[0] = self._linear(5, self.phi_sizes[0])

    @staticmethod
    def _linear(inputs, outputs):
        layer = nn.Linear(inputs, outputs)
        nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
        nn.init.zeros_(layer.bias)
        return layer

    @classmethod
    def _layers(cls, inputs, sizes):
        layers = []
        for outputs in sizes:
            layers.extend((cls._linear(inputs, outputs), nn.ReLU()))
            inputs = outputs
        return nn.Sequential(*layers)

    @property
    def constructor_kwargs(self):
        return dict(experiment=self.experiment, level=self.level, head=self.kind,
                    phi_sizes=list(self.phi_sizes), f_sizes=list(self.f_sizes))

    def encode(self, batch):
        particles, mask = batch['particles'], batch['mask'].bool()
        width = 4 if self.experiment == 'leading_jet' else 5
        if particles.ndim != 3 or particles.shape[-1] != width or mask.shape != particles.shape[:2]:
            raise ValueError('Particle shape or occupancy mask does not match the experiment')
        mask = mask & (particles[..., 0] > 0)
        valid = particles.masked_fill(~mask.unsqueeze(-1), 0)
        if self.experiment == 'yukawa':
            scale = 140. if self.level == 'sim' else 450.
            features = torch.cat((valid[..., :4] / scale, valid[..., 4:] / 10), dim=-1)
        elif self.experiment == 'h1':
            phi = torch.remainder(valid[..., 2] + math.pi, 2 * math.pi) - math.pi
            features = torch.stack((valid[..., 0] / 100, valid[..., 1], phi,
                                    valid[..., 3] / 10, valid[..., 4]), dim=-1)
        else:
            features = torch.stack((valid[..., 0] / 100, valid[..., 1], valid[..., 2],
                                    valid[..., 3] / 10), dim=-1)
        return dict(particles=features, mask=mask)

    def forward_logits(self, batch):
        encoded = self.encode(batch)
        pooled = (self.phi(encoded['particles']) * encoded['mask'].unsqueeze(-1)).sum(dim=1)
        return self.head(self.event_net(pooled))

    def forward(self, batch):
        logits = self.forward_logits(batch)
        if self.kind == 'classifier':
            return logits[..., 1] - logits[..., 0]
        raw = logits.squeeze(-1)
        if self.kind == 'generator':
            raw = raw.to(torch.float64)
            return torch.where(torch.isfinite(raw), F.softplus(raw), raw)
        return raw


def make_model(config, role):
    level = 'gen' if role in {'generator', 'step2', 'unfolder'} else 'sim'
    head = role if role in {'generator', 'discriminator'} else 'classifier'
    return ParticleFlowNetwork(config['experiment'], level, head,
                               config.get('phi_sizes', (100, 100, 256)),
                               config.get('f_sizes', (100, 100, 100)))
