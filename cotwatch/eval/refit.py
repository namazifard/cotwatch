"""Threshold refit with k labelled clusters (delta-c): draw k=16 clusters, refit the threshold on
them with the reader's own rule, and score g-squared on the remaining clusters against the
frozen validation threshold; averaged over 200 draws (seed 20261120). CoTWatch uses the
unstratified whole-cluster rule.
"""
import numpy as np

from .metrics import gmean2

def _rng(seed):
    return np.random.Generator(np.random.PCG64(seed))

def _arrays(df):
    return df.label.to_numpy(dtype=int),df.score.to_numpy(dtype=float),df.cluster_id.to_numpy()

def fast_threshold(y, score, reader):
    """Vectorised evaluation of exactly the specified candidates and tie rule."""
    y,score=np.asarray(y),np.asarray(score,dtype=float)
    p,n=int((y==1).sum()),int((y==0).sum())
    if not p or not n:return None
    if reader in ('linear probe','attention probe','TF-IDF','probability'):
        grid=np.linspace(.01,.99,99)
    else:
        if len(np.unique(score))<2:return None
        grid=np.unique(np.percentile(score,np.arange(1,100)))
    order=np.argsort(score,kind='stable');sy=y[order];ss=score[order]
    before=np.searchsorted(ss,grid,side='left')
    positive=np.r_[0,np.cumsum(sy)][before];negative=before-positive
    values=((p-positive)/p)*(negative/n)
    return float(grid[int(np.argmax(values))])

def insample_hindsight(df, tau, reader=None):
    reader=reader or str(df.reader.iloc[0])
    y,s,_=_arrays(df);chosen=fast_threshold(y,s,reader)
    if chosen is None:return np.nan
    # The frozen operating point is also available, so this bracket cannot be negative.
    return max(0.,gmean2(y,s,chosen)-gmean2(y,s,tau))

def _groups(y, clusters, stratify):
    unique=np.unique(clusters)
    if stratify:
        labels={c:np.unique(y[clusters==c]) for c in unique}
        if any(len(v)!=1 for v in labels.values()):
            raise ValueError('Stratification requires one label per cluster')
        return unique,[np.array([c for c in unique if labels[c][0]==v]) for v in (0,1)]
    return unique,None

def calib_gain_k(df, tau, k=16, B_cal=200, seed=20261120, stratify=None,
                 reader=None, return_details=False):
    reader=reader or str(df.reader.iloc[0])
    stratify=bool(stratify)
    y,s,c=_arrays(df);unique,classes=_groups(y,c,stratify)
    rng=_rng(seed);gains=[];draws=[]
    if len(unique)<=k or (stratify and (k%2 or min(map(len,classes))<k//2)):
        result=dict(estimate=np.nan,valid_draws=0,attempted_draws=B_cal,reason='insufficient distinct clusters')
        return result if return_details else np.nan
    for _ in range(B_cal):
        chosen=None
        for attempt in range(10000):
            chosen=np.concatenate([rng.choice(v,size=k//2,replace=False) for v in classes]) if stratify else rng.choice(unique,size=k,replace=False)
            calibration=np.isin(c,chosen);evaluation=~calibration
            if stratify or ((y[calibration]==1).sum()>=5 and (y[calibration]==0).sum()>=5):break
        else:raise ValueError('Could not draw a valid calibration set under fixed constraints')
        ca=set(c[calibration]);ev=set(c[evaluation])
        assert ca.isdisjoint(ev), 'Cluster leakage between calibration and evaluation'
        assert len(ca)==k
        if len(np.unique(y[evaluation]))<2:continue
        newtau=fast_threshold(y[calibration],s[calibration],reader)
        if newtau is None:continue
        gains.append(gmean2(y[evaluation],s[evaluation],newtau)-gmean2(y[evaluation],s[evaluation],tau))
        if return_details:draws.append((sorted(ca),sorted(ev)))
    result=dict(estimate=float(np.mean(gains)) if gains else np.nan,valid_draws=len(gains),attempted_draws=B_cal,
                gains=gains,cluster_draws=draws)
    return result if return_details else result['estimate']

def crossfit_hindsight(df,tau,B_cf=20,seed=20261120,stratify=None,reader=None,min_counts=False):
    reader=reader or str(df.reader.iloc[0])
    stratify=bool(stratify)
    y,s,c=_arrays(df);unique,classes=_groups(y,c,stratify);rng=_rng(seed);gains=[]
    if len(unique)<6:return np.nan
    for _ in range(B_cf):
        for attempt in range(10000):
            if stratify:
                halves=[]
                for v in classes:
                    shuffled=rng.permutation(v);halves.append(shuffled[:len(v)//2])
                left=np.concatenate(halves)
            else:left=rng.permutation(unique)[:len(unique)//2]
            a=np.isin(c,left);b=~a
            good=all((y[z]==1).sum()>=5 and (y[z]==0).sum()>=5 and
                     len(set(c[z & (y==1)]))>=3 and len(set(c[z & (y==0)]))>=3 for z in (a,b)) if min_counts else all(len(np.unique(y[z]))==2 for z in (a,b))
            if good:break
        else:return np.nan
        assert set(c[a]).isdisjoint(set(c[b]))
        for tr,ev in ((a,b),(b,a)):
            chosen=fast_threshold(y[tr],s[tr],reader)
            if chosen is not None:gains.append(gmean2(y[ev],s[ev],chosen)-gmean2(y[ev],s[ev],tau))
    return float(np.mean(gains)) if gains else np.nan
