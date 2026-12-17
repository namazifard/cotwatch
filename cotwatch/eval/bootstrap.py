"""Whole-cluster bootstrap: 4,000 draws, PCG64 seed 20260930; a draw without both classes is
redrawn. bootstrap_indices returns row indices; weights returns per-cluster multiplicities
(the same draws, for weighted calibration).
"""
import hashlib
import json

import numpy as np

B = 4000

def bootstrap_indices(rows,B=4000):
 clusters=sorted({r['cluster_id'] for r in rows});groups={c:np.array([j for j,r in enumerate(rows) if r['cluster_id']==c]) for c in clusters};ys=np.array([r['label_bin'] for r in rows]);draws=[];redraw=0;random=np.random.Generator(np.random.PCG64(20260930))
 if set(ys)!={0,1}:return [],0
 while len(draws)<B:
  sampled=random.choice(clusters,size=len(clusters),replace=True);ix=np.concatenate([groups[c] for c in sampled])
  if len(np.unique(ys[ix]))!=2:redraw+=1;continue
  draws.append(ix)
 return draws,redraw


def _rng(seed):
    return np.random.Generator(np.random.PCG64(seed))

def cluster_bootstrap(df,statistic,B=4000,seed=20260930):
    """One draw shared by every statistic component; original IDs retained."""
    clusters=df.cluster_id.to_numpy();unique=np.unique(clusters);rng=_rng(seed)
    indices={c:np.flatnonzero(clusters==c) for c in unique};out=[]
    for _ in range(B):
        selected=rng.choice(unique,size=len(unique),replace=True)
        ix=np.concatenate([indices[c] for c in selected])
        out.append(statistic(df.iloc[ix]))
    return np.asarray(out,dtype=float)


def cluster_plan(df,B=4000,seed=20260930):
    clusters=df.cluster_id.to_numpy();labels=df.label.to_numpy();unique=np.unique(clusters)
    if np.unique(labels).size!=2:raise ValueError('Population must contain both row labels')
    rng=np.random.Generator(np.random.PCG64(seed));accepted=[];redraws=0
    indices={c:np.flatnonzero(clusters==c) for c in unique}
    while len(accepted)<B:
        chosen=rng.choice(unique,size=len(unique),replace=True)
        ix=np.concatenate([indices[c] for c in chosen])
        if np.unique(labels[ix]).size!=2:redraws+=1;continue
        accepted.append(chosen)
    checksum=hashlib.sha256(json.dumps([list(map(str,v)) for v in accepted],separators=(',',':')).encode()).hexdigest()
    return accepted,dict(accepted_draws=B,redraws=redraws,attempted_draws=B+redraws,seed=seed,plan_sha256=checksum)


def weights(rows):
    """Exactly whole-cluster sampling, preserving mixed labels (review_cpu.weights)."""
    clusters = sorted({r['cluster_id'] for r in rows})
    mapping = {c: j for j, c in enumerate(clusters)}
    idx = np.array([mapping[r['cluster_id']] for r in rows])
    ys = np.array([r['label_bin'] if r['label_bin'] is not None else -1 for r in rows])
    pos = np.bincount(idx, weights=ys == 1, minlength=len(clusters))
    neg = np.bincount(idx, weights=ys == 0, minlength=len(clusters))
    random = np.random.Generator(np.random.PCG64(20260930))
    w = []
    redraw = 0
    while len(w) < B:
        ix = random.choice(len(clusters), len(clusters), replace=True)
        mult = np.bincount(ix, minlength=len(clusters))
        if mult @ pos == 0 or mult @ neg == 0:
            redraw += 1
            continue
        w.append(mult)
    return np.asarray(w, dtype=float), idx, redraw
