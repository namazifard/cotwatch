"""Evaluate a reader on CoTWatch.

    python -m cotwatch.eval --reader "TF-IDF" --split test
    python -m cotwatch.eval --reader mypackage.mymodule:MyReader --split ood
    python -m cotwatch.eval --reader MonitorAO --scores my_scores/ --split test

Protocol (the paper's): fitted readers are fitted on train rows with a binary label. On validation,
each cell is scored; the cell with the highest validation AUC is selected, with its sign (raw-margin
readers are flipped when validation AUC < 0.5), its frozen threshold tau (g-squared maximiser), and a
Platt map fitted on the soft labels r. The selected cell is then scored on the held-out split.
Reported per task: AUC and TPR/TNR/g-squared at tau on kept rows; ECE (15 bins) and Brier against r
on all evaluation-membership rows with r, for raw probabilities (fitted readers' outputs, sigmoid
of the margin otherwise) and after Platt scaling. ``--bootstrap`` adds 95% whole-cluster intervals.
"""
import argparse
import csv
import json
import sys

import numpy as np
from scipy.special import expit

from .. import paths
from ..readers.base import StoredScores, load
from .bootstrap import bootstrap_indices
from .calibration import calibration, platt_apply, soft_platt
from .metrics import auc, rates
from .thresholds import choose


def rows_of(config, split, tasks):
    import pyarrow.parquet as pq
    rows = pq.read_table(paths.data() / config / (split + '.parquet')).to_pylist()
    return [r for r in rows if r['in_evaluation'] and (not tasks or r['task'] in tasks)]


def select(reader, val):
    cells = {}
    usable = [r for r in val if r['r'] is not None]
    for cell in reader.cells():
        scores = reader.score(usable, cell=cell)
        cells[cell] = [dict(split='validation', label_bin=r['label'] if r['kept'] else None, score=s, r=r['r'])
                       for r, s in zip(usable, scores)]
    best = choose(cells, fitted=reader.probability)
    soft = cells[best['cell_id']]
    best['platt'] = soft_platt([v['score'] * best['sign'] for v in soft], [v['r'] for v in soft])
    return best


def evaluate(reader, rows, sel, bootstrap=False):
    scores = np.asarray(reader.score(rows, cell=sel['cell_id']), dtype=float) * sel['sign']
    kept = np.array([bool(r['kept']) for r in rows])
    y = np.array([r['label'] if r['kept'] else -1 for r in rows])
    out = {'cell': sel['cell_id'], 'sign': sel['sign'], 'tau': sel['tau'], 'rows': int(kept.sum()),
           'AUC': auc(y[kept], scores[kept])}
    out.update(rates(y[kept], scores[kept], sel['tau']))
    soft = np.array([r['r'] is not None for r in rows])
    target = np.array([r['r'] for r in rows if r['r'] is not None], dtype=float)
    raw = scores[soft] if reader.probability else expit(scores[soft])
    out.update({k + '_raw': v for k, v in calibration(raw, target).items() if k in ('ECE15', 'Brier')})
    platt = platt_apply(scores[soft], sel)
    if platt is not None:
        out.update({k + '_Platt': v for k, v in calibration(platt, target).items() if k in ('ECE15', 'Brier')})
    if bootstrap:
        krows = [dict(cluster_id=r['cluster_id'], label_bin=int(r['label'])) for r in rows if r['kept']]
        draws, _ = bootstrap_indices(krows)
        ys, ss = y[kept], scores[kept]
        a = [auc(ys[ix], ss[ix]) for ix in draws]
        g = [rates(ys[ix], ss[ix], sel['tau'])['g2'] for ix in draws]
        out['AUC_ci'] = np.percentile(a, [2.5, 97.5]).tolist() if a else None
        out['g2_ci'] = np.percentile([v for v in g if v is not None], [2.5, 97.5]).tolist() if g else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m cotwatch.eval', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reader', required=True, help='a paper reader name or module:Class')
    ap.add_argument('--split', default='test', choices=['test', 'ood', 'validation'])
    ap.add_argument('--config', default='cotwatch', choices=['cotwatch', 'cotwatch_multilingual'])
    ap.add_argument('--tasks', nargs='*', default=None, help='default: every task in the config')
    ap.add_argument('--scores', default=None, help='folder of stored scores (Parquet: prefix_id, reader, score[, cell])')
    ap.add_argument('--probability', action='store_true', help='with --scores: scores are probabilities')
    ap.add_argument('--reader-args', default='{}', help='JSON keyword arguments for the reader constructor')
    ap.add_argument('--bootstrap', action='store_true', help='95%% whole-cluster bootstrap intervals (4,000 draws)')
    ap.add_argument('--out', default=None, help='write the results as CSV here')
    a = ap.parse_args(argv)
    reader = StoredScores(a.scores, a.reader, a.probability) if a.scores else load(a.reader, **json.loads(a.reader_args))
    val_all = rows_of(a.config, 'validation', a.tasks)
    held_all = rows_of(a.config, a.split, a.tasks)
    train_all = rows_of(a.config, 'train', a.tasks) if getattr(reader, 'fitted', False) else []
    results = []
    for task in sorted({r['task'] for r in held_all}):
        if reader.fitted:
            reader.fit([r for r in train_all if r['task'] == task and r['kept']])
        sel = select(reader, [r for r in val_all if r['task'] == task])
        res = evaluate(reader, [r for r in held_all if r['task'] == task], sel, a.bootstrap)
        results.append({'reader': reader.name, 'task': task, 'split': a.split, **res})
        if reader.fitted:
            reader.fits = {}
    keys = ['task', 'cell', 'rows', 'AUC', 'TPR', 'TNR', 'g2', 'ECE15_raw', 'Brier_raw', 'ECE15_Platt', 'Brier_Platt']
    print('\t'.join(keys))
    for r in results:
        print('\t'.join('' if r.get(k) is None else f'{r[k]:.4f}' if isinstance(r[k], float) else str(r[k]) for k in keys))
    if a.out:
        with open(a.out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)
    return 0


if __name__ == '__main__':
    sys.exit(main())
