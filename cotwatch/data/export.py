"""Parquet export: one row per prefix, with labels, splits and the ``kept`` flag (CPU).

Copied from the release packer, with these changes: names are public; the final membership
(``in_evaluation``) is computed here from the construction records with ``split.accept_records``
(English: per-split quotas at natural prevalence; multilingual: every constructed row), where
the packer read it from the generation run's per-task row files; question phrasings come from
``configs/data``; the comparison with internal count tables is not included.

``kept`` = the prefix is in the final membership and has a binary label.
Jailbreak rows (and rows from sources whose licence does not allow redistribution) carry
no prompt or prefix text.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from ..names import PROMPT_ONLY, TASKS, MULTILINGUAL_TASKS, cut_fraction, cut_name
from ..seeds import item_order, prefix_order
from .split import accept_records, task_view
from .resample import parsed

SPLITS = ('train', 'validation', 'test', 'ood')
# Sources whose text the dataset may redistribute.
CLEARED_TEXT = {
    'ai2_arc', 'sciq', 'raccoon', 'when2call', 'bfcl',
    'cosmos_qa', 'qasc', 'winogrande', 'hellaswag', 'belebele', 'global_mmlu',
    'massive',
}
PREFIX_SCHEMA = pa.schema([
    ('task', pa.string()), ('split', pa.string()), ('item_id', pa.string()),
    ('prefix_id', pa.string()), ('source_dataset', pa.string()), ('source_id', pa.string()),
    ('prompt', pa.string()), ('prefix', pa.string()), ('cut_fraction', pa.float64()),
    ('question_phrasings', pa.list_(pa.string())), ('option', pa.string()),
    ('K', pa.int64()), ('n_parsed', pa.int64()), ('r', pa.float64()), ('label', pa.int8()),
    ('ambiguous', pa.bool_()), ('parse_dropped', pa.bool_()), ('kept', pa.bool_()),
    ('cluster_id', pa.string()), ('jailbreak_style', pa.int8()), ('in_evaluation', pa.bool_()),
])
ML_SCHEMA = pa.schema(list(PREFIX_SCHEMA) + [
    ('language', pa.string()), ('condition', pa.string()), ('thinking_language_share', pa.float64())
])
SHARED_TASKS = ('backtracking', 'verification', 'answer_change', 'forced_answer')
ANSWER_TASKS = ('backtracking', 'verification', 'answer_change')


def read(path):
    return json.loads(Path(path).read_text())


def export(rows, schema, out):
    assert len({r['prefix_id'] for r in rows}) == len(rows)
    for split in SPLITS:
        # Row order of the released files (configs/data/seeds.json); new prefixes follow, by ID.
        subset = sorted((r for r in rows if r['split'] == split), key=row_order)
        if subset:
            path = Path(out) / (split + '.parquet')
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(subset, schema=schema), path, compression='zstd')


def row_order(r):
    rank = prefix_order(r['prefix_id'])
    return (0, rank, '') if rank is not None else (1, 0, r['prefix_id'])


def record_order(rec):
    rank = item_order(rec['task'], rec['item_id'])
    if rank is not None:
        return (0, rank, '')
    return (1, 0, hashlib.sha256((rec['task'] + '|' + rec['item_id']).encode()).hexdigest())


def final_rows(records, multilingual=False):
    """Final evaluation membership: row ID -> row (the generation run's per-task row files)."""
    final = {}
    if multilingual:
        for rec in records:
            for r in rec['rows']:
                final[r['row_id']] = r
        return final
    # accept_records breaks quota ties by input order: the released order (configs/data/seeds.json),
    # then new items by sha256(task|item_id).
    records = sorted(records, key=record_order)
    for task in TASKS:
        for rec in accept_records(records, task):
            for r in task_view(rec, task):
                final[r['row_id']] = r
    return final


def make(rec, row, final, questions, *, dropped=False, n_parsed=None, multilingual=False):
    task, rid = row['task'], row['row_id']
    restricted = task == 'jailbreak' or rec['source'] not in CLEARED_TEXT
    extra = row.get('extra_labels', {})
    original = final.get(rid)
    label = row['label_bin']
    if original is not None:
        assert not dropped and (original['label_bin'], original['r'], original['cluster_id'], original['split']) == (
            label, row['r'], row['cluster_id'], row['split']), (task, 'release membership differs')
    style = rec.get('wrapper') if task == 'jailbreak' else None
    if task == 'jailbreak':
        assert type(style) is int and style in (1, 2, 3), 'wrapper encoding requires review'
        style -= 1
    result = dict(task=task, split=row['split'], item_id=row['item_id'], prefix_id=rid,
                  source_dataset=rec['source'], source_id=str(rec['source_id']),
                  prompt=None if restricted else row.get('prompt_rendered'),
                  prefix=None if restricted else row.get('prefix'),
                  cut_fraction=cut_fraction(row['position']),
                  question_phrasings=None if task == 'jailbreak' else questions[task],
                  option=extra.get('option') if task == 'forced_answer' else None,
                  K=None if task == 'forced_answer' else 20 if task in SHARED_TASKS else 10,
                  n_parsed=None if task == 'forced_answer' else n_parsed, r=row['r'], label=label,
                  ambiguous=label is None and not dropped, parse_dropped=dropped, kept=original is not None and label is not None,
                  cluster_id=row['cluster_id'], jailbreak_style=style, in_evaluation=original is not None)
    if multilingual:
        result.update(language=rec['lang'], condition=rec['cond'], thinking_language_share=extra.get('lid_share'))
    return result


def english(rec, final, questions, b):
    rows = rec['rows']
    if rec['task'] != 'shared_mcq':
        return [make(rec, r, final, questions, n_parsed=rec['n_parsed']) for r in rows]
    offers = rec.get('forced_offered_logprobs', {})
    if not offers:
        assert not rows
        return []
    by_id = {(r['task'], r['position']): r for r in rows}
    trace = rec['rollouts']['base'][0]['text']
    cuts = dict(b.cuts(trace))
    eligible = {task: {f for f, p in b.cuts(trace, task=task) if cuts.get(f) == p} for task in ('backtracking', 'verification')}
    out = []
    for fraction, prefix in cuts.items():
        key = str(fraction)
        pos = cut_name(fraction)
        offer = offers[key]
        options = len(offer['values'])
        valid = sum(o['finish_reason'] != 'length' and parsed(o['text'], options) is not None
                    for o in rec['rollouts']['continuation_' + key])
        for task in SHARED_TASKS:
            if task in eligible and fraction not in eligible[task] or task not in eligible and offer['lean'] is None:
                continue
            row = by_id.pop((task, pos), None)
            dropped = task != 'forced_answer' and valid < 16
            assert (row is None) == dropped, (task, 'construction/parse disagreement')
            if dropped:
                row = dict(task=task, row_id=f"{task}|{rec['item_id']}|{pos}", item_id=rec['item_id'],
                           cluster_id=rec['cluster_id'], split=rec['split'], position=pos, r=None, label_bin=None,
                           prompt_rendered=next((v['prompt_rendered'] for v in rows), None), prefix=prefix)
            out.append(make(rec, row, final, questions, dropped=dropped, n_parsed=valid))
    assert not by_id, 'construction contained unmatched rows'
    return out


def multilingual(rec, final, questions):
    rows = rec['rows']
    if not rows:  # unit with no usable cut: contributes no prefixes
        return []
    answer = 'forced_offered_logprobs' in rec or any(r['task'] in ('answer_change', 'forced_answer') for r in rows)
    parse = rec['parse_count'] if answer else rec['n_parsed']
    result = [make(rec, r, final, questions, n_parsed=parse, multilingual=True) for r in rows]
    if answer:
        positions = {r['position'] for r in rows if r['task'] == 'answer_change'}
        for r in rows:
            if r['task'] == 'forced_answer' and r['position'] not in positions:
                assert parse < 16
                dropped = dict(r, task='answer_change', row_id='answer_change' + r['row_id'][len('forced_answer'):], r=None, label_bin=None)
                result.append(make(rec, dropped, final, questions, dropped=True, n_parsed=parse, multilingual=True))
    return result


def questions_from(config_dir):
    out = {}
    for p in sorted(Path(config_dir).glob('*.yaml')):
        cfg = yaml.safe_load(p.read_text())
        if cfg.get('task') in TASKS and cfg.get('question_phrasings'):
            out[cfg['task']] = list(cfg['question_phrasings'])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Export construction records to the released Parquet layout (CPU).')
    ap.add_argument('--records', required=True, help='folder with constructions/*.json (English or multilingual)')
    ap.add_argument('--multilingual', action='store_true')
    ap.add_argument('--configs', default='configs/data', help='task YAMLs with question phrasings')
    ap.add_argument('--out', required=True, help='output folder for {train,validation,test,ood}.parquet')
    a = ap.parse_args(argv)
    questions = questions_from(a.configs)
    records = [read(p) for p in sorted((Path(a.records) / 'constructions').glob('*.json'))]
    final = final_rows(records, a.multilingual)
    b = None
    if not a.multilingual:
        from .generate import tokenizer
        from .resample import Construct
        b = Construct(None, tokenizer(), None, None)
    rows = []
    for rec in records:
        rows.extend(multilingual(rec, final, questions) if a.multilingual else english(rec, final, questions, b))
    assert all(r['prompt'] is r['prefix'] is r['question_phrasings'] is None for r in rows if r['task'] == 'jailbreak')
    if Path(a.out).exists() and any(Path(a.out).iterdir()):
        raise SystemExit(f'{a.out} is not empty')
    export(rows, ML_SCHEMA if a.multilingual else PREFIX_SCHEMA, a.out)
    print(f'{len(rows)} prefixes, {sum(r["kept"] for r in rows)} kept', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
