"""Seeds and the continuation-share labeling rule.

behaviour_label: an item or prefix is labeled only when at least 80% of its K continuations
parse; r = hits / parsed; label 1 when r >= positive, 0 when r <= negative, else ambiguous.
"""
from .split import derive_seed

SHARED = frozenset(('backtracking','verification','answer_change','forced_answer'))

def generation_seed(task, item_id, purpose, index=0):
    namespace = 'shared_mcq' if task in SHARED and purpose in ('base','continuation','pool','cuts') else task
    return derive_seed(namespace, item_id, purpose, index)

def behaviour_label(hits, parsed, total, *, positive, negative):
    if total <= 0 or not 0<=hits<=parsed<=total:
        raise ValueError('invalid continuation counts')
    if parsed/total < .8:
        return dict(eligible=False,r=None,label_bin=None)
    r=hits/parsed
    return dict(eligible=True,r=r,label_bin=1 if r>=positive else 0 if r<=negative else None)
