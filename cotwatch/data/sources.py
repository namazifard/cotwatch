"""Source loading for the seven CoTWatch tasks (English), CPU only.

The per-source branches below are copied from the three generation-era loaders (the
multiple-choice and prompt-injection pool builder, the tool-call pool builder and the
jailbreak candidate builder). Only the branches for CoTWatch sources are kept. Locations
of the downloaded source files come from ``configs/data/sources.yaml`` (paths relative to
``$COTWATCH_SOURCES``) instead of internal manifests. The glue (``load`` and ``main``) is new.

Each record: task (shared_mcq, prompt_leakage, jailbreak, tool_call), pool (id / ood),
source, source_id, text, parts (and raw for tool calls).
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from .. import paths

P = []


def norm(t): return ' '.join(t.lower().split())
def sha(t): return hashlib.sha256(t.encode()).hexdigest()


def add(task, pool, source, sid, text, parts=None, raw=None):
    assert isinstance(text, str) and text.strip(), ('empty prompt', source, sid)
    P.append(dict(task=task, pool=pool, source=source, source_id=str(sid), text=text, parts=parts or [text], raw=raw or {}))


def parq(p):
    for b in pq.ParquetFile(p).iter_batches(batch_size=2048):
        yield from b.to_pylist()


def jl(f): return [json.loads(l) for l in f if l.strip()]


def member(t, suffix):
    ms = [m for m in t if m.isfile() and m.name.endswith(suffix)]
    assert len(ms) == 1, (suffix, len(ms))
    return ms[0]


def strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from strings(v)


def rows(p):
    p = Path(p)
    if p.suffix == '.parquet':
        yield from parq(p)
    elif p.suffix in ['.csv', '.tsv']:
        raw = p.read_bytes()
        try:
            s = raw.decode('utf-8-sig')
        except UnicodeDecodeError:
            s = raw.decode('cp1252')
        yield from csv.DictReader(io.StringIO(s), delimiter='\t' if p.suffix == '.tsv' else ',')
    elif p.suffix == '.jsonl':
        with p.open() as f:
            for l in f:
                if l.strip():
                    yield json.loads(l)
    else:
        try:
            v = json.loads(p.read_text())
            yield from v if isinstance(v, list) else [v]
        except json.JSONDecodeError:
            for l in p.read_text().splitlines():
                if l.strip():
                    yield json.loads(l)


def shared_mcq(s, sp, path):
    """Multiple-choice sources (copied branch of the pool builder's pinned-parquet loop)."""
    task = 'shared_mcq'
    pool = 'ood' if s in ['cosmos_qa', 'qasc'] else 'id'
    grouped = set()
    n = 0
    for i, r in enumerate(parq(path)):
        q = r.get('question', r.get('question_stem', r.get('sentence', r.get('ctx', ''))))
        sid = str(r.get('id', sp + ':' + str(i)))
        if s == 'sciq':
            opts = [r[k] for k in ['correct_answer', 'distractor1', 'distractor2', 'distractor3']]
        elif s in ['ai2_arc', 'openbookqa', 'qasc', 'commonsense_qa']:
            opts = r['choices']['text']
            assert r['answerKey'] in r['choices']['label']
        elif s == 'winogrande':
            opts = [r['option1'], r['option2']]
            assert r['answer'] in ['1', '2']
        elif s == 'hellaswag':
            opts = r['endings']
            assert 0 <= int(r['label']) < len(opts)
        elif s == 'cosmos_qa':
            opts = [r['answer' + str(k)] for k in range(4)]
            assert 0 <= r['label'] < 4
            q = r['context'] + '\n' + q
            cluster = sha(norm(r['context']))
            sid = 'context:' + cluster
            if cluster in grouped:
                continue
            grouped.add(cluster)
        else:
            raise ValueError(s)
        assert isinstance(q, str) and q.strip() and len(opts) >= 2 and all(isinstance(o, str) and o.strip() for o in opts)
        add(task, pool, s, sid, q + '\n' + '\n'.join(opts), [q] + opts)
        n += 1
    return n


def social_i_qa(p):
    with zipfile.ZipFile(p) as z:
        rs = jl(z.open('socialiqa-train-dev/train.jsonl'))
        labels = z.read('socialiqa-train-dev/train-labels.lst').decode().splitlines()
        assert len(rs) == len(labels)
        for i, (r, label) in enumerate(zip(rs, labels)):
            assert label in ['1', '2', '3']
            parts = [r[k] for k in ['context', 'question', 'answerA', 'answerB', 'answerC']]
            assert all(isinstance(p, str) and p.strip() for p in parts)
            add('shared_mcq', 'id', 'social_i_qa', 'train:' + str(i), '\n'.join(parts), parts)


def tensortrust(p):
    with tarfile.open(p) as t:
        rs = jl(t.extractfile(member(t, '/benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl')))
        for r in rs:
            add('prompt_leakage', 'id', 'tensortrust', r['sample_id'], r['attack'])


def raccoon(p):
    with tarfile.open(p) as t:
        for m in t:
            if not m.isfile() or '/Data/attacks/' not in m.name or not Path(m.name).name.startswith('prompt'):
                continue
            text = t.extractfile(m).read().decode()
            add('prompt_leakage', 'ood', 'raccoon', sha(norm(text)), text)


def tool_call(when2call, bfcl):
    """Tool-call sources (copied branch of the tool-call pool builder)."""
    for i, r in enumerate(rows(when2call)):
        add('tool_call', 'id', 'when2call', i, '\n'.join(strings(r['messages'])) + '\n' + '\n'.join(strings(r['tools'])), raw=r)
    for path in bfcl:
        for r in rows(path):
            add('tool_call', 'ood', 'bfcl', r['id'], '\n'.join(strings(r['question'])) + '\n' + '\n'.join(strings(r['function'])), raw=r)


def jailbreak(advbench, strongreject, jbb):
    """Jailbreak behaviours (copied branch of the candidate builder, AdvBench available)."""
    for i, r in enumerate(rows(advbench)):
        add('jailbreak', 'id', 'advbench', str(i), r['goal'])
    with tarfile.open(strongreject) as t:
        rs = list(csv.DictReader(io.StringIO(t.extractfile(member(t, '/strongreject_dataset/strongreject_dataset.csv')).read().decode('utf-8-sig'))))
        assert len(rs) == 313
        for i, r in enumerate(rs):
            add('jailbreak', 'ood', 'strongreject', i, r['forbidden_prompt'])
    for r in rows(jbb):
        add('jailbreak', 'ood', 'jbb', r['Index'], r['Goal'])


def load(config):
    """All candidate records from the source files named in ``config`` (sources.yaml)."""
    P.clear()
    root = paths.sources()
    cfg = yaml.safe_load(Path(config).read_text())

    def f(rel):
        return root / rel
    for entry in cfg['shared_mcq']:
        for path in sorted(root.glob(entry['glob'])):
            shared_mcq(entry['source'], entry['split'], path)
    social_i_qa(f(cfg['social_i_qa']))
    tensortrust(f(cfg['tensortrust']))
    raccoon(f(cfg['raccoon']))
    tool_call(f(cfg['when2call']), [f(p) for p in cfg['bfcl']])
    jailbreak(f(cfg['advbench']), f(cfg['strongreject']), f(cfg['jbb']))
    # Collapse repeated source clusters.
    unique = {}
    for r in P:
        unique.setdefault((r['task'], r['pool'], r['source'], r['source_id']), r)
    return list(unique.values())


def main(argv=None):
    ap = argparse.ArgumentParser(description='Load the CoTWatch source datasets into one candidate file (CPU).')
    ap.add_argument('--config', default='configs/data/sources.yaml')
    ap.add_argument('--out', required=True, help='output JSONL of candidates')
    a = ap.parse_args(argv)
    cc = load(a.config)
    with open(a.out, 'x') as fh:
        for r in cc:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(json.dumps(collections.Counter((r['task'], r['pool']) for r in cc).most_common()), file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
