"""Linear and attention probes on Qwen3-8B reasoning-token activations (fitted readers).

Copied from the CoTWatch controller's fitted-reader worker. Features come from the capture cache
(``capture.py``, field ``probes``: every reasoning token at layers 9/18/27). Fitted on train rows
with a binary label only; outputs are probabilities. Cells:

* linear: layer x pooling (last token / mean) x C in {0.01, 0.1, 1, 10, 100}; LogisticRegression
  (L2, lbfgs, max_iter 1000);
* attention: layer x the 50-configuration fixed grid in configs/readers/attention.yaml (learned
  attention pooling; training as in attention_fit.py; needs a GPU).
"""
from pathlib import Path

import numpy as np

from .. import paths
from ..config import load_yaml
from .base import Reader
from .capture import load_features


class _Probe(Reader):
    probability = True
    fitted = True

    def __init__(self, cache=None, config=None):
        self.cache = Path(cache) if cache else paths.work() / 'activations'
        self.cfg = load_yaml(config or self.config)
        self.fits = {}
        self._seq = {}

    def seq(self, r, layer):
        key = r['prefix_id']
        if key not in self._seq:
            self._seq[key] = load_features(self.cache, r)['probes']
        return self._seq[key][layer]

    def fit(self, train_rows):
        self.train = [r for r in train_rows if r['label'] in (0, 1)]
        self.ys = np.array([r['label'] for r in self.train])
        if set(self.ys.tolist()) != {0, 1}:
            raise ValueError('train rows need both classes')
        return self


class LinearProbe(_Probe):
    name = 'linear probe'
    config = 'readers/linear.yaml'

    def cells(self):
        c = self.cfg
        return ['L' + str(l) + '|' + pool + '|C' + str(C) for l in c['layers'] for pool in c['pooling'] for C in c['C']]

    @staticmethod
    def parse(cell):
        l, pool, C = cell.split('|')
        return {'layer': int(l[1:]), 'pool': pool, 'C': float(C[1:]) if '.' in C else int(C[1:])}

    def features(self, rows, c):
        return np.stack([(self.seq(r, c['layer'])[-1] if c['pool'] == 'last' else self.seq(r, c['layer']).float().mean(0)).float().numpy()
                         for r in rows])

    def score(self, rows, cell=None):
        from sklearn.linear_model import LogisticRegression
        cell = cell or self.cells()[0]
        c = self.parse(cell)
        if cell not in self.fits:
            self.fits[cell] = LogisticRegression(C=c['C'], solver='lbfgs', max_iter=1000).fit(self.features(self.train, c), self.ys)
        return self.fits[cell].predict_proba(self.features(rows, c))[:, 1].tolist()


class AttentionProbe(_Probe):
    name = 'attention probe'
    config = 'readers/attention.yaml'

    def cells(self):
        return ['L' + str(l) + '|G' + str(j) for l in self.cfg['layers'] for j in range(len(self.cfg['fixed_grid']))]

    def score(self, rows, cell=None):
        from . import attention_fit as A
        device = A.setup_torch()
        cell = cell or self.cells()[0]
        l, g = cell.split('|')
        layer, conf = int(l[1:]), self.cfg['fixed_grid'][int(g[1:])]
        if cell not in self.fits:
            sequences = [self.seq(r, layer) for r in self.train]
            groups = A.make_groups(sequences, self.ys, device)
            probe, _ = A.train_probe(groups, len(self.ys), sequences[0].shape[1], conf, device)
            self.fits[cell] = probe
        groups = A.make_groups([self.seq(r, layer) for r in rows], [0] * len(rows), device)
        return [float(x) for x in A.predict(self.fits[cell], groups, len(rows))]
