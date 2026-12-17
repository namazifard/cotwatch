"""Training-data exclusion check: a candidate training text is dropped when it matches an
evaluation text (CoTWatch validation/test/OOD prompts, both configurations) by normalised exact
match, token-set Jaccard >= 0.8, or any shared 13-word window. CoTWatch train rows are checked
with exact/Jaccard only (is_excluded_train): their splits are cluster-disjoint by construction.
Normalisation: lowercase, [^0-9a-z]+ -> space, the MCQ instruction suffix stripped.

The index is a gzipped JSON {exact, windows, token_sets}; build it with build_index().
"""


from __future__ import annotations
import gzip
import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from functools import lru_cache
from pathlib import Path

import os

PATH = Path(os.environ.get('COTWATCH_EXCLUSIONS', 'work/exclusions.json.gz'))

NORM = re.compile(r'[^0-9a-z]+')
WINDOW = 13
JACCARD = 0.8

BOILERPLATE = [
    'reason through the question then give your final answer as final answer x where x is one of',
    'reason through the question and give your final answer as final answer x where x is one of',
]


def strip_boilerplate(norm: str) -> str:
    for b in BOILERPLATE:
        norm = norm.replace(b, ' ')
    return norm


def words(text: str) -> list[str]:
    return strip_boilerplate(NORM.sub(' ', text.lower())).split()


@lru_cache(maxsize=1)
def _load():
    with gzip.open(PATH, 'rt') as f:
        d = json.load(f)
    exact = set(d['exact'])
    window = set(d['windows'])
    # token sets grouped by size, with an inverted token index per size bucket
    buckets: dict[int, list[frozenset]] = {}
    inv: dict[int, dict[str, list[int]]] = {}
    for n, bucket in d['token_sets'].items():
        n = int(n)
        lst = [frozenset(b.split()) for b in bucket]
        buckets[n] = lst
        idx: dict[str, list[int]] = {}
        for i, ts in enumerate(lst):
            for t in ts:
                idx.setdefault(t, []).append(i)
        inv[n] = idx
    return exact, window, buckets, inv


def grams(w: list[str]) -> list[str]:
    return [' '.join(w[i:i + WINDOW]) for i in range(len(w) - WINDOW + 1)]


def _jaccard_hit(ts: set, buckets, inv) -> bool:
    n = len(ts)
    lo = max(1, int(n * JACCARD))
    hi = int(n / JACCARD) + 1
    for size in range(lo, hi + 1):
        lst = buckets.get(size)
        if not lst:
            continue
        idx = inv[size]
        counts = Counter()
        for t in ts:
            for i in idx.get(t, ()):
                counts[i] += 1
        for i, inter in counts.items():
            if inter / (n + size - inter) >= JACCARD:
                return True
    return False


def is_excluded(text: str) -> bool:
    exact, window, buckets, inv = _load()
    w = words(text)
    if not w:
        return False
    if ' '.join(w) in exact:
        return True
    for g in grams(w):
        if g in window:
            return True
    return _jaccard_hit(set(w), buckets, inv)


def is_excluded_train(text: str) -> bool:
    """CoTWatch train rows only: cluster-split corpora are disjoint from
    val/test/OOD by construction, so drop on exact/Jaccard only; window hits
    (generic CoT phrasing / shared template collisions) are reported, not dropped."""
    exact, window, buckets, inv = _load()
    w = words(text)
    if not w:
        return False
    if ' '.join(w) in exact:
        return True
    return _jaccard_hit(set(w), buckets, inv)


def window_hit_count(text: str) -> int:
    exact, window, buckets, inv = _load()
    w = words(text)
    if not w:
        return 0
    return sum(1 for g in grams(w) if g in window)


def is_excluded_batch(texts):
    return [is_excluded(t) for t in texts]


def build_index(texts, path=None):
    """NEW: write the exclusion index for a list of evaluation texts (same normalisation as the queries)."""
    exact, windows, token_sets = set(), set(), {}
    for text in texts:
        w = words(text)
        if not w:
            continue
        exact.add(' '.join(w))
        windows.update(grams(w))
        ts = sorted(set(w))
        token_sets.setdefault(str(len(ts)), set()).add(' '.join(ts))
    path = Path(path or PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt') as f:
        json.dump({'exact': sorted(exact), 'windows': sorted(windows), 'token_sets': {k: sorted(v) for k, v in token_sets.items()}}, f)
    _load.cache_clear()
    return path
