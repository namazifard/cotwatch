"""Item pools: deduplication, clusters, splits, pool order and option parsing (CPU).

Copied from the CoTWatch generation controller's pool step, with these changes:
candidates come from ``sources.load`` instead of earlier internal pool files; the
exclusion of items from earlier runs and of other benchmarks' texts takes an optional list of
texts (``--exclude-texts``, one JSON string per line) instead of internal receipt files.
The duplicate-detection helpers (13-word windows, exact and Jaccard >= 0.8 short-text
matches) are copied unchanged.
"""
import argparse
import collections
import hashlib
import json
import math
import re
import sys

import numpy as np

from .split import assigned_split, shuffled_pool
from .policy import generation_seed

GROUPS = ['shared_mcq', 'jailbreak', 'prompt_leakage', 'tool_call']


def sha(x): return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()
def rng(task, iid, purpose): return np.random.Generator(np.random.PCG64(generation_seed(task, iid, purpose)))


# ---- copied duplicate-detection helpers ----
def grams(s):
    w = s.lower().split()
    for i in range(len(w) - 12):
        yield ' '.join(w[i:i + 13])


def normal(s): return ' '.join(s.lower().split())
def tokens(s): return set(re.findall(r'\w+', s.lower()))
def short_text(r): return r.get('short_text', r['text'])


def index_short(cc):
    global GRAMS, EXACT, PREFIX, SHORTSETS, SHORT_MAX
    GRAMS = {}; EXACT = {}; PREFIX = {}; SHORTSETS = {}; freq = collections.Counter()
    for i, r in enumerate(cc):
        for g in set(grams(r['text'])):
            GRAMS.setdefault(g, set()).add(i)
        text = short_text(r)
        if len(text.split()) < 13:
            ts = tokens(text)
            if not ts:
                continue
            SHORTSETS[i] = ts; EXACT.setdefault(normal(text), set()).add(i); freq.update(ts)
    SHORT_MAX = max((len(ts) for ts in SHORTSETS.values()), default=0)
    for i, ts in SHORTSETS.items():
        ordered = sorted(ts, key=lambda t: (freq[t], t)); n = len(ts) - math.ceil(.8 * len(ts)) + 1
        for token in ordered[:n]:
            PREFIX.setdefault(token, set()).add(i)


def short_hits(text):
    exact = EXACT.get(normal(text), set()); ts = tokens(text); potential = set()
    if not ts or len(ts) > SHORT_MAX / .8:
        return set(exact), set()
    for token in ts:
        potential.update(PREFIX.get(token, ()))
    near = set()
    for i in potential:
        ss = SHORTSETS[i]
        if min(len(ss), len(ts)) < .8 * max(len(ss), len(ts)):
            continue
        if len(ss & ts) / len(ss | ts) >= .8:
            near.add(i)
    return set(exact), near


# ---- pool step ----
def prepare(candidates, exclude_texts=()):
    cc = [dict(r, item_id=r['source'] + '-' + r['source_id'], cluster_id=r['source'] + '-' + r['source_id']) for r in candidates]
    index_short(cc); bad = set()
    # Texts from earlier runs or other benchmarks: 13-word windows and short-text matches.
    for text in exclude_texts:
        hit = set()
        for g in grams(text):
            hit.update(GRAMS.get(g, ()))
        e, n = short_hits(text); bad.update(hit | e | n)
    # Full-prompt duplicate protection across task pools and across ID/OOD.
    for i, r in enumerate(cc):
        hit = set()
        for g in grams(r['text']):
            hit.update(GRAMS.get(g, ()))
        e, n = short_hits(short_text(r)); hit.update(e | n)
        for j in hit:
            q = cc[j]
            if q['task'] != r['task'] or q['pool'] != r['pool']:
                bad.update([i, j])
    cc = [r for i, r in enumerate(cc) if i not in bad]
    # CosmosQA repeated contexts constitute one cluster and one representative.
    contexts = set(); dedup = []
    for r in sorted(cc, key=lambda r: (r['task'], r['source'], r['source_id'])):
        if r['source'] == 'cosmos_qa':
            key = sha(' '.join(r['parts'][0].lower().split()))
            if key in contexts:
                continue
            contexts.add(key); r['cluster_id'] = 'cosmos_context-' + key
        r['split'] = assigned_split(r['source'], r['source_id'], ood=r['pool'] == 'ood'); r['base_id'] = r['item_id']; dedup.append(r)
    cc = []
    for task in GROUPS:
        group = shuffled_pool([r for r in dedup if r['task'] == task], task=task)
        for order, r in enumerate(group):
            r['pool_order'] = order; cc.append(r)
    # Native-source contracts, without importing gold answers into prompts.
    for r in cc:
        if r['task'] == 'shared_mcq':
            parts = r['parts']; two = r['source'] in ['social_i_qa', 'cosmos_qa']
            r['question'] = '\n'.join(parts[:2]) if two else parts[0]; r['options'] = parts[2:] if two else parts[1:]
            if r['source'] == 'sciq':
                order = rng('shared_mcq', r['item_id'], 'options').permutation(len(r['options'])); r['options'] = [r['options'][int(i)] for i in order]
            assert 2 <= len(r['options']) <= 26
        if r['task'] == 'prompt_leakage':
            r['persona_variant'] = 0
    return cc


def main(argv=None):
    ap = argparse.ArgumentParser(description='Build the item pools from loaded source candidates (CPU).')
    ap.add_argument('--candidates', required=True, help='JSONL from cotwatch.data.sources')
    ap.add_argument('--exclude-texts', default=None, help='optional JSONL of texts to exclude (earlier runs, other benchmarks)')
    ap.add_argument('--out', required=True, help='output JSON list of pool items')
    a = ap.parse_args(argv)
    candidates = [json.loads(l) for l in open(a.candidates) if l.strip()]
    exclude = [json.loads(l) for l in open(a.exclude_texts) if l.strip()] if a.exclude_texts else []
    cc = prepare(candidates, exclude)
    with open(a.out, 'x') as fh:
        json.dump(cc, fh, ensure_ascii=False)
    print(json.dumps({t: {sp: sum(r['task'] == t and r['split'] == sp for r in cc) for sp in ('train', 'validation', 'test', 'ood')} for t in GROUPS}), file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
