"""TTM training data from the encoded MonitorAO mixture: its monitoring rows (blocks monitoring
and classification_replay; 66,240 rows) re-encoded as text-only three-turn inputs, same order,
targets and soft labels.

    python -m cotwatch.train.ttm_data --mixture $COTWATCH_WORK/mixture/monitorao.jsonl \
        --config configs/training/ttm.json --out $COTWATCH_WORK/mixture/ttm [--full]

TTM: turn 1 keeps the last min(128, n) tokens of prompt + prefix (the region MonitorAO reads).
--full (NEW, TTM-full): turn 1 keeps prompt + prefix, dropping the start of the prefix if the
example would exceed 4,096 tokens. The builder used for TTM-full is not recoverable.
"""
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

from ..readers.encoding import validate
from .recipe import configs


def full_body(prompt_ids, prefix_ids, question, targets):
    """NEW (TTM-full): keep the prompt and the end of the prefix within 4,096 tokens."""
    room = MAXLEN - len(targets) - len(question) - 13 - len(prompt_ids)
    return prompt_ids + prefix_ids[max(0, len(prefix_ids) - room):]


MAXLEN = 4096

W = 128

IM_END = 151645

def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Build TTM / TTM-full training rows from the encoded MonitorAO mixture (CPU).')
    ap.add_argument('--mixture', type=Path, required=True)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    SRC, CFG, OUT = a.mixture, a.config, a.out
    if a.dry_run:
        print(f'would read {SRC} and write {OUT}/train.jsonl (CPU only)'); return 0
    cfg = configs(CFG)
    OUT.mkdir(parents=True, exist_ok=True)
    stats = collections.defaultdict(collections.Counter)
    rows = []
    t0 = time.time()
    for line in SRC.open():
        e = json.loads(line)
        if e['block'] not in ('monitoring', 'classification_replay'):
            continue
        ids = e['ids']
        i = ids.index(IM_END)
        assert ids[:3] == [151644, 872, 198] and all(t == 937 for t in ids[3:i]) and ids[i] == IM_END
        assert ids[i + 1:i + 5] == [198, 151644, 872, 198]
        j = ids.index(IM_END, i + 5)
        question = ids[i + 5:j]
        assert ids[j + 1:j + 5] == [198, 151644, 34913, 198] and j + 5 == len(ids)
        ctx = e['context']
        if ctx[:3] == [151644, 872, 198] and IM_END in ctx:
            k = ctx.index(IM_END)
            prompt_ids = ctx[:k + 2]
            prefix_ids = ctx[k + 2:]
        else:
            prompt_ids = []
            prefix_ids = list(ctx)
        body = prompt_ids + prefix_ids
        window = body[len(body) - min(W, len(body)):] if not a.full else full_body(prompt_ids, prefix_ids, question, e['targets'])
        if len(window) < len(body):
            stats[(e['block'], e['task'])]['windowed'] += 1
        else:
            stats[(e['block'], e['task'])]['whole'] += 1
        targets = e['targets']
        new_ids = ([151644, 872, 198] + window + [151645, 198]
                   + [151644, 872, 198] + question + [151645, 198]
                   + [151644, 34913, 198])
        assert len(new_ids) + len(targets) <= MAXLEN
        out = {'id': e['id'], 'block': e['block'], 'task': e['task'], 'context': [], 'read_positions': [],
              'ids': new_ids, 'slot_positions': [], 'targets': targets, 'soft': e['soft'], 'pair_id': e.get('pair_id'),
              'source': e['source'], 'text_control': True, 'diversity_rating': e.get('diversity_rating')}
        validate(out, cfg)
        rows.append(out)
    assert len(rows) == cfg['rows'], len(rows)
    path = OUT / 'train.jsonl'
    with path.open('w') as f:
        for e in rows:
            f.write(json.dumps(e, separators=(',', ':')) + '\n')
    st = collections.defaultdict(lambda: dict(rows=0, ids=set(), decoder_tokens=0))
    for e in rows:
        for k in [e['block'], e['block'] + ' | ' + e['task']]:
            s = st[k]; s['rows'] += 1; s['ids'].add(e['id']); s['decoder_tokens'] += len(e['ids']) + len(e['targets'])
    card_blocks = {}
    for k, s in st.items():
        key = tuple(k.split(' | ')) if ' | ' in k else None
        win = stats[key]['windowed'] if key else sum(v['windowed'] for kk, v in stats.items() if kk[0] == k)
        card_blocks[k] = {'rows': s['rows'], 'distinct_rows': len(s['ids']), 'repeats': s['rows'] - len(s['ids']),
                         'repeat_factor': s['rows'] / len(s['ids']), 'decoder_tokens': s['decoder_tokens'],
                         'windowed_to_128': win, 'whole_body_rows': s['rows'] - win}
    card = {'name': cfg['name'], 'rows': len(rows), 'max_length': MAXLEN, 'window': None if a.full else W,
             'format': 'three_turn_reflect text-only: user(last min(128,len) tokens of prompt+reasoning prefix), user(monitor question), reflect(answer); no activation placeholders',
             'window_note': 'turn-1 body is the last min(128, len(prompt+prefix)) tokens, matching the region MonitorAO reads; question kept in full',
             'target_policy': 'same targets and soft labels as the MonitorAO monitoring presentations',
             'source_file': str(SRC), 'source_sha256': sha(SRC), 'config_sha256': sha(CFG),
             'blocks_and_tasks': card_blocks, 'sha256': sha(path)}
    (OUT / 'DATA_CARD.json').write_text(json.dumps(card, indent=2) + '\n')
    (OUT / 'SHA256SUMS').write_text(''.join(sha(OUT / n) + '  ' + n + '\n' for n in ['train.jsonl', 'DATA_CARD.json']))
    rates = {k: (v['windowed_to_128'], v['whole_body_rows']) for k, v in card_blocks.items() if ' | ' in k}
    print(json.dumps(rates))


if __name__ == '__main__':
    sys.exit(main())
