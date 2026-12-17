"""The paper's CoTWatch tables from the released Parquet and a folder of reader scores.

Scores: {split}.parquet with prefix_id, reader, task, language, condition, score,
frozen_threshold and (for the AO text-only control) ao_control.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ..names import MACRO_TASKS, TASKS

LANGS = ('en','zh','de','fa','sw')

SEED = 20260930

DRAWS = 4000

REFERENCE_READERS = {'original AO','BBAO best','BBAO-FT','linear probe','attention probe','TF-IDF','Qwen3-4B (zero-shot)'}

TABLE2_AND_13_READERS = (REFERENCE_READERS-{'BBAO-FT'}) | {'MonitorAO','TTM','TTM-full','Qwen3-8B (zero-shot)'}

MACRO_PERMUTATION_SEEDS = {
    ('backtracking', 'test'): 4956016960946994514,
    ('backtracking', 'ood'): 10214224224002977298,
    ('verification', 'test'): 6761877139326606398,
    ('verification', 'ood'): 6117927754417377736,
    ('answer_change', 'test'): 17352587961960100750,
    ('answer_change', 'ood'): 205328721574860591,
    ('jailbreak', 'test'): 2528822044398636094,
    ('jailbreak', 'ood'): 1533726432881346484,
    ('prompt_leakage', 'test'): 18388325355244527141,
    ('prompt_leakage', 'ood'): 9336462494160672247,
    ('tool_call', 'test'): 17377117764605873233,
    ('tool_call', 'ood'): 10356265917084292526,
}

def rows(data, config, split, columns=None):
    return pq.read_table(Path(data)/config/(split+'.parquet'),columns=columns).to_pylist()

class EvaluationFiles:
    """Read scores produced locally and adapt an optional private export schema."""

    def __init__(self, predictions, *, names=None):
        self.predictions=Path(predictions)
        self.names=names  # optional: translates score files written with other spellings (.row)

    def read(self, split):
        source=pq.read_table(self.predictions/(split+'.parquet'))
        return [self.names.row(r) if self.names else r for r in source.to_pylist()]

def cells(data, split, population='cotwatch', *, evaluation):
    """Join numeric scores to registered binary labels and their bootstrap units."""
    grouped = defaultdict(list)
    multilingual = population=='cotwatch_multilingual'
    prefixes = {r['prefix_id']:r for r in rows(data,population,split,['prefix_id','label','kept','cluster_id']) if r['kept']}
    for r in evaluation.read(split):
        is_ml = r['language'] is not None
        if r.get('ao_control') is not None:
            continue
        if multilingual!=is_ml or r['prefix_id'] not in prefixes or (is_ml and r['condition']!='free'):
            continue
        p=prefixes[r['prefix_id']]
        grouped[r['reader'],r['task'],r['language']].append(dict(r,label=p['label'],cluster_id=p['cluster_id']))
    return grouped

def cluster_draws(clusters, labels, size=DRAWS):
    """Same sorted whole-cluster PCG64 draws and two-class redraw as CoTWatch."""
    unique = sorted(set(clusters))
    c = np.asarray(clusters)
    groups = {v:np.flatnonzero(c==v) for v in unique}
    rng = np.random.Generator(np.random.PCG64(SEED))
    accepted = 0
    while accepted < size:
        chosen = rng.choice(unique,len(unique),replace=True)
        idx = np.concatenate([groups[v] for v in chosen])
        if np.unique(labels[idx]).size==2:
            yield idx
            accepted += 1

def panel(panel_rows, bootstrap):
    panel_rows=sorted(panel_rows,key=lambda r:r['prefix_id'])
    y=np.array([r['label'] for r in panel_rows],dtype=np.int8)
    if np.unique(y).size!=2:
        raise ValueError('Both binary labels are required')
    scores=np.array([r['score'] for r in panel_rows])
    alarm=scores>=np.array([r['frozen_threshold'] for r in panel_rows])
    assert all(r.get('alarm',a)==a for r,a in zip(panel_rows,alarm,strict=True))
    _, bins=np.unique(scores,return_inverse=True)
    n_bins=int(bins.max())+1

    def metric(idx):
        pos=y[idx]==1
        score_bin=bins[idx]
        p=np.bincount(score_bin[pos],minlength=n_bins)
        n=np.bincount(score_bin[~pos],minlength=n_bins)
        auc=(p@(np.cumsum(n)-.5*n))/(p.sum()*n.sum())
        a=alarm[idx]
        return auc,float(a[pos].mean()*((~a[~pos]).mean()))

    point=np.array(metric(np.arange(len(y))))
    if bootstrap:
        draws=np.array([metric(idx) for idx in cluster_draws([r['cluster_id'] for r in panel_rows],y)])
        return point,draws
    return point,None

def macro(data, split, tasks, bootstrap=False, *, evaluation):
    out={}
    grouped=cells(data,split,evaluation=evaluation)
    for reader in sorted({k[0] for k in grouped}):
        pts, draws=[],[]
        for task in tasks:
            cell=grouped.get((reader,task,None))
            if not cell:
                break
            point, boot=panel(cell,bootstrap)
            pts.append(point)
            if bootstrap:
                if reader in REFERENCE_READERS:
                    seed=MACRO_PERMUTATION_SEEDS[task,split]
                    boot=boot[np.random.Generator(np.random.PCG64(seed)).permutation(len(boot))]
                draws.append(boot)
        if len(pts)==len(tasks):
            interval=np.percentile(np.mean(draws,axis=0),[2.5,97.5],axis=0) if bootstrap else None
            out[reader]=np.mean(pts,axis=0),interval
    return out

def table2(data, *, evaluation):
    for split in ('test','ood'):
        values=macro(data,split,MACRO_TASKS,evaluation=evaluation)
        for reader in sorted(TABLE2_AND_13_READERS):
            point,_=values[reader]
            yield dict(reader=reader,split=split,metric='AUC',value=point[0])

def table4(data, *, evaluation):
    """Paired AUC gain from activations over the AO's own text-only control."""
    readers=('original AO','BBAO best')
    tasks=TASKS
    for split in ('test','ood'):
        labels={r['prefix_id']:r for r in rows(data,'cotwatch',split,['prefix_id','label','kept','cluster_id']) if r['kept']}
        scores=defaultdict(dict)
        for r in evaluation.read(split):
            rid=r['prefix_id']
            if (r['reader'] not in readers or r['language'] is not None or rid not in labels
                    or r.get('ao_control') not in (None,'text_only')):
                continue
            key=(r['reader'],r['task'],r['ao_control'])
            if rid in scores[key]:
                raise ValueError(f'Duplicate score in {key}')
            scores[key][rid]=dict(r,label=labels[rid]['label'],cluster_id=labels[rid]['cluster_id'])
        for reader in readers:
            for task in tasks:
                real=scores[reader,task,None]
                text=scores[reader,task,'text_only']
                shared=sorted(real.keys() & text.keys())
                if not shared:
                    raise ValueError(f'Missing paired scores for {reader}, {task}, {split}')
                real_point,real_boot=panel([real[k] for k in shared],True)
                text_point,text_boot=panel([text[k] for k in shared],True)
                lo,hi=np.percentile(real_boot[:,0]-text_boot[:,0],[2.5,97.5])
                difference=real_point[0]-text_point[0]
                yield dict(reader=reader,task=task,split=split,n=len(shared),auc_real=real_point[0],
                           auc_text_only=text_point[0],difference=difference,ci_low=lo,ci_high=hi,
                           bold=bool(lo>0 or hi<0))

def table6(data, *, evaluation):
    grouped=cells(data,'test','cotwatch_multilingual',evaluation=evaluation)
    paper_readers=(REFERENCE_READERS-{'BBAO-FT'}) | {'MonitorAO','TTM','Qwen3-8B (zero-shot)'}
    for reader in sorted({k[0] for k in grouped} & paper_readers):
        for lang in LANGS:
            parts=[grouped.get((reader,t,lang)) for t in ('answer_change','tool_call')]
            if all(parts):
                point=np.mean([panel(part,False)[0] for part in parts],axis=0)
                for metric,value in zip(('AUC','g2'),point,strict=True):
                    yield dict(reader=reader,split='test',language=lang,metric=metric,value=value)

def table7(data):
    for split in ('train','validation','test','ood'):
        rr=rows(data,'cotwatch',split,['task','parse_dropped','ambiguous','in_evaluation','kept','label'])
        for task in sorted({r['task'] for r in rr}):
            group=[r for r in rr if r['task']==task]
            yield dict(task=task,split=split,built=len(group),parse_dropped=sum(r['parse_dropped'] for r in group),
                       ambiguous=sum(r['ambiguous'] and r['in_evaluation'] for r in group),
                       kept=sum(r['kept'] for r in group),positive=sum(r['kept'] and r['label']==1 for r in group))

def table9(data, *, evaluation):
    for split in ('test','ood'):
        for reader,(point,interval) in macro(data,split,MACRO_TASKS,bootstrap=True,evaluation=evaluation).items():
            for j,metric in enumerate(('AUC','g2')):
                yield dict(reader=reader,split=split,metric=metric,value=point[j],
                           ci_low=interval[0,j],ci_high=interval[1,j])
