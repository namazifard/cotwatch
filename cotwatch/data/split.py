"""Cluster-safe splits, pool order and the per-split quotas with natural prevalence.

Split = hash bucket of (source, source ID): 60% train, 15% validation, 25% test; OOD pools
are fixed by source. Quotas are counted in items; items are accepted in pool order until the
split has its quota and its minority floor. Majority items are never dropped to reach a floor.
"""
from hashlib import sha256

import numpy as np

from ..seeds import stored_seed

# Values from the CoTWatch generation controller.
QUOTAS={'train':150,'validation':75,'test':150,'ood':120};FLOORS={'train':40,'validation':0,'test':40,'ood':30}

MASTER_SEED = 20260930

def derive_seed(task, item_id, purpose, index=0, *, seed=MASTER_SEED):
    stored = stored_seed(task, item_id, purpose, index) if seed == MASTER_SEED else None
    if stored is not None:  # a released draw (configs/data/seeds.json)
        return stored
    message = f"{seed}|{task}|{item_id}|{purpose}|{index}"
    return int.from_bytes(sha256(message.encode()).digest()[:8], "big")

def bucket(source, source_id, *, seed=MASTER_SEED):
    return int(sha256(f"{seed}|{source}|{source_id}".encode()).hexdigest(), 16) % 1000

def assigned_split(source, source_id, *, ood=False, seed=MASTER_SEED):
    if ood:
        return "ood"
    value = bucket(source, source_id, seed=seed)
    return "train" if value < 600 else "validation" if value < 750 else "test"

def shuffled_pool(pool, *, task, seed=MASTER_SEED):
    """Canonical input order, then PCG64 shuffle once, independent of shard."""
    pool = sorted(pool, key=lambda r: (r["source"], r["source_id"]))
    rng = np.random.Generator(np.random.PCG64(derive_seed(task, "", "pool", seed=seed)))
    return [pool[int(i)] for i in rng.permutation(len(pool))]


def task_view(rec,task):return [r for r in rec['rows'] if r['task']==task]

def contributions(rec,task):
 rows=task_view(rec,task);binary=[r for r in rows if r['label_bin'] in [0,1]]
 return bool(binary),{v:bool(any(r['label_bin']==v for r in binary)) for v in [0,1]}

def filled(rs,task,sp):
 relevant=[r for r in rs if r['split']==sp];n=sum(contributions(r,task)[0] for r in relevant);floor={v:sum(contributions(r,task)[1][v] for r in relevant) for v in [0,1]}
 return n>=QUOTAS[sp] and min(floor.values())>=FLOORS[sp]

def accept_records(rs,task):
 # Natural-prevalence prefixes: no surplus majority dropping to attain a floor.
 accepted=[]
 for sp in QUOTAS:
  candidates=sorted([r for r in rs if r['split']==sp],key=lambda r:(r['pool_order'],r.get('persona_variant',0)))
  for r in candidates:
   if filled(accepted,task,sp):break
   if contributions(r,task)[0] or task in ['verification','answer_change'] and any(row['r'] is not None for row in task_view(r,task)):accepted.append(r)
 return accepted
