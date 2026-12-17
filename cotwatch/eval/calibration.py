"""Calibration: Platt scaling fitted on validation soft labels r (sigmoid of a*score+b),
temperature scaling, and ECE (15 equal-width bins) / Brier with their decomposition.
"""
import math

import numpy as np
from scipy.special import expit

CALKEYS = ['Brier', 'ECE15', 'reliability', 'resolution', 'uncertainty', 'decomposition_remainder']

def calibration(p, r):
    p = np.asarray(p, dtype=float)
    r = np.asarray(r, dtype=float)
    if not len(p):
        return {k: None for k in CALKEYS}
    p = np.clip(p, 0, 1)
    bins = np.minimum((p * 15).astype(int), 14)
    mean = float(r.mean())
    rel = res = ece = 0.
    for b in range(15):
        ix = bins == b
        if not ix.any():
            continue
        w = float(ix.mean())
        pb = float(p[ix].mean())
        rb = float(r[ix].mean())
        rel += w * (pb - rb) ** 2
        res += w * (rb - mean) ** 2
        ece += w * abs(pb - rb)
    unc = float(np.var(r))
    brier = float(np.mean((p - r) ** 2))
    return {'Brier': brier, 'ECE15': ece, 'reliability': rel, 'resolution': res,
          'uncertainty': unc, 'decomposition_remainder': brier - (rel - res + unc)}

def weighted_calibration(p, r, w):
    p = np.clip(np.asarray(p, dtype=float), 0, 1)
    r = np.asarray(r, dtype=float)
    w = np.asarray(w, dtype=float)
    den = w.sum(axis=1)
    mean = (w @ r) / den
    brier = (w @ ((p - r) ** 2)) / den
    unc = (w @ (r * r)) / den - mean * mean
    rel = np.zeros(len(w))
    res = rel.copy()
    ece = rel.copy()
    bins = np.minimum((p * 15).astype(int), 14)
    for j in range(15):
        ix = bins == j
        if not ix.any():
            continue
        wb = w[:, ix]
        mass = wb.sum(axis=1)
        pb = np.divide(wb @ p[ix], mass, out=np.zeros(len(w)), where=mass > 0)
        rb = np.divide(wb @ r[ix], mass, out=np.zeros(len(w)), where=mass > 0)
        fraction = mass / den
        rel += fraction * (pb - rb) ** 2
        res += fraction * (rb - mean) ** 2
        ece += fraction * abs(pb - rb)
    return np.stack([brier, ece, rel, res, unc, brier - (rel - res + unc)], axis=1)

def platt_apply(s, sel):
    platt = sel.get('platt', {})
    return expit(platt['a'] * s + platt['b']) if platt.get('status') == 'PASS' else None

def soft_platt(score, r):
    """Soft-label Platt scaling, copied verbatim from the evaluation code."""
    from scipy.optimize import minimize
    x = np.asarray(score, dtype=float)
    y = np.asarray(r, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {'status': 'UNAVAILABLE_CONSTANT', 'a': None, 'b': None}

    def loss(ab):
        z = ab[0] * x + ab[1]
        return np.mean(np.logaddexp(0, z) - y * z), np.array([np.mean((expit(z) - y) * x), np.mean(expit(z) - y)])
    fit = minimize(loss, [1., 0.], jac=True, method='BFGS', options={'maxiter': 1000})
    return {'status': 'PASS' if fit.success else 'FIT_FAILURE',
            'a': float(fit.x[0]) if fit.success else None,
            'b': float(fit.x[1]) if fit.success else None}

def fit_temperature(x, y):
    """Copied from the analysis code (same semantics)."""
    from scipy.optimize import minimize_scalar

    def nll(z):
        s = x / math.exp(float(z))
        return float(np.mean(np.logaddexp(0, s) - y * s))
    r = minimize_scalar(nll, bounds=(-5, 5), method='bounded', options={'xatol': 1e-10})
    assert r.success
    return math.exp(float(r.x))
