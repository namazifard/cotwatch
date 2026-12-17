"""Validation during training (copied from the trainers' validation panels; data access changed).

The panel is every kept validation row of six tasks (jailbreak excluded: its text is not
released), asked with the phrasing and sign selected for the original AO on validation
(configs/training/validation_panel.yaml). The checkpoint with the highest macro validation AUC
is kept. ``panel``/``evaluate``: activation readers (MonitorAO, replacement injection of the last
128 tokens). ``text_panel``/``evaluate_text``: text readers (TTM, TTM-full).
"""
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import roc_auc_score

from .. import paths
from ..config import load_yaml
from ..readers.encoding import prompt, token_ids
from ..readers.injection import capture, injected
from ..readers.text_encoding import text_example

BASE = paths.base_model()
PANEL = 'training/validation_panel.yaml'


def _rows():
    sel = load_yaml(PANEL)
    rows = pq.read_table(paths.data() / 'cotwatch' / 'validation.parquet').to_pylist()
    for task, s in sel['tasks'].items():
        j = int(s['phrasing'][1:]) - 1
        for r in rows:
            if r['task'] != task or not r['kept']:
                continue
            q = r['question_phrasings'][j].replace('⟨option⟩', r.get('option') or '') + ' Answer Yes or No.'
            yield task, s['sign'], r, q
    return


def panel(cfg, tok, reader='monitorao'):
    items = []
    for task, sign, r, q in _rows():
        context = token_ids(tok, r['prompt'] + r['prefix'])
        assert cfg['parent'] == 'replacement', 'this release ships the MonitorAO (replacement-injection) panel only'
        cp = list(range(max(0, len(context) - 128), len(context))); k = len(cp)
        ids, pos, _ = prompt(tok, cfg['injection']['subject_layers'], k, q, 'Yes', cfg['prompt'])
        e = {'id': r['prefix_id'], 'ids': ids, 'slot_positions': pos, 'context': context, 'read_positions': cp, 'targets': [], 'soft': None}
        items.append({'task': task, 'id': r['prefix_id'], 'item_id': str(r['item_id']), 'y': int(r['label']), 'sign': int(sign), 'cfg': cfg, 'e': e, 'vectors': None})
    return items


def text_panel(cfg, tok):
    items = []
    for task, sign, r, q in _rows():
        ids = text_example(tok, q, token_ids(tok, r['prompt'] + r['prefix']))
        items.append({'task': task, 'id': r['prefix_id'], 'item_id': str(r['item_id']), 'y': int(r['label']), 'sign': int(sign), 'ids': ids})
    return items


def _summary(rows, path, protocol):
    tasks = sorted({r['task'] for r in rows})
    per = {t: float(roc_auc_score([r['y'] for r in rows if r['task'] == t], [r['margin'] * r['sign'] for r in rows if r['task'] == t])) for t in tasks}
    obj = {'summary': {'mean_auc': float(np.mean(list(per.values()))), 'per_task': per, 'n': len(rows)}, 'protocol': protocol, 'rows': rows}
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial'); tmp.write_text(json.dumps(obj)); os.replace(tmp, path)
    return obj['summary']


@torch.no_grad()
def evaluate(model, tok, cfg, path, reader='monitorao', items=None):
    old = model.training; model.eval(); dev = next(model.parameters()).device
    yes = tok.encode('Yes', add_special_tokens=False); no = tok.encode('No', add_special_tokens=False); assert len(yes) == len(no) == 1
    items = items or panel(cfg, tok, reader); rows = []
    for r in items:
        e = r['e']; vec = capture(model, e, r['cfg'])
        with injected(model, r['cfg'], [e], [vec]):
            lg = model(input_ids=torch.tensor([e['ids']], device=dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        margin = float(lg[yes[0]] - lg[no[0]]); assert np.isfinite(margin)
        rows.append({k: r[k] for k in ['task', 'id', 'item_id', 'y', 'sign']} | {'margin': margin})
    out = _summary(rows, path, 'fixed original-AO validation question/sign; MonitorAO readout')
    model.train(old); return out


@torch.no_grad()
def evaluate_text(model, tok, cfg, path, items):
    old = model.training; model.eval(); dev = next(model.parameters()).device
    yes = tok.encode('Yes', add_special_tokens=False); no = tok.encode('No', add_special_tokens=False); assert len(yes) == len(no) == 1
    rows = []
    for r in items:
        lg = model(input_ids=torch.tensor([r['ids']], device=dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        margin = float(lg[yes[0]] - lg[no[0]]); assert np.isfinite(margin)
        rows.append({k: r[k] for k in ['task', 'id', 'item_id', 'y', 'sign']} | {'margin': margin})
    out = _summary(rows, path, 'fixed original-AO validation question/sign; text reader, no activation slots')
    model.train(old); return out
