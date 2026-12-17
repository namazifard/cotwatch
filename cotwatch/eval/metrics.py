"""AUC (ties averaged), g-squared = TPR x TNR at a fixed threshold, and the validation threshold rules.

Raw-margin readers: the threshold is the g-squared maximiser over the 1st..99th validation
percentiles. Fitted readers (probability outputs): the grid 0.01..0.99.
"""
import numpy as np

def _ranks(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    s = x[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r

def auc(y, s):
    y = np.asarray(y)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = _ranks(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))

def gmean2(y, s, thr):
    """TPR * TNR at a fixed threshold."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    p, n = y == 1, y == 0
    if not p.any() or not n.any():
        return None
    tpr = float((s[p] >= thr).mean())
    tnr = float((s[n] < thr).mean())
    return tpr * tnr

def pick_threshold(y, s):
    """99-point sweep over validation score percentiles; return best value."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if len(np.unique(s)) < 2 or (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return None
    cand = np.percentile(s, np.arange(1, 100))
    best, bt = -1.0, None
    for t in np.unique(cand):
        g = gmean2(y, s, t)
        if g is not None and g > best:
            best, bt = g, float(t)
    return bt

def tpr_tnr(y, s, thr):
    """(TPR, TNR) at a fixed threshold -- the two halves of g-mean^2."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    p, n = y == 1, y == 0
    if not p.any() or not n.any() or thr is None:
        return (None, None)
    return (float((s[p] >= thr).mean()), float((s[n] < thr).mean()))


threshold_99q = pick_threshold


def threshold_probgrid(y, score):
    """Threshold rule for probability readers (linear probe, attention probe, TF-IDF).

    Fixed np.linspace(0.01,0.99,99); equality positive; first maximum.
    """
    y,score=np.asarray(y),np.asarray(score,dtype=float)
    if not (y==0).any() or not (y==1).any():
        return None
    grid=np.linspace(0.01,0.99,99)
    return float(grid[int(np.argmax([gmean2(y,score,t) for t in grid]))])

def threshold_rule(reader):
    return threshold_probgrid if reader in ('linear','attention','sae','tfidf') else threshold_99q


def rates(y,s,tau):
 y=np.asarray(y);s=np.asarray(s)
 if tau is None or not len(y):return {'g2':None,'TPR':None,'TNR':None}
 p=float(np.mean(s[y==1]>=tau)) if np.any(y==1) else None;n=float(np.mean(s[y==0]<tau)) if np.any(y==0) else None
 return {'g2':p*n if p is not None and n is not None else None,'TPR':p,'TNR':n}
