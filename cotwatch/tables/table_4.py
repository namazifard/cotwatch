"""Reproduce Table 4 and its paired intervals from local CoTWatch Parquet.

    python -m cotwatch.tables.table_4 DATA SCORES

DATA is the released Parquet folder; SCORES is a folder of {split}.parquet reader scores
(columns: prefix_id, reader, task, language, condition, score, frozen_threshold, ao_control).
"""
import argparse
import csv
from pathlib import Path
import sys

from .common import EvaluationFiles, table4

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('--markdown',action='store_true',help='Bold effects whose 95%% interval excludes zero')
    parser.add_argument('local_predictions',type=Path,help='Directory of predictions produced by running the readers')
    args=parser.parse_args(argv)
    rows=list(table4(args.data,evaluation=EvaluationFiles(args.local_predictions)))
    if args.markdown:
        print('| Reader | Task | Split | Paired ΔAUC | 95% CI |')
        print('|---|---|---|---:|---|')
        for r in rows:
            effect=f"{r['difference']:+.2f}"
            if r['bold']:
                effect=f'**{effect}**'
            print(f"| {r['reader']} | {r['task']} | {r['split']} | {effect} | [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] |")
    else:
        writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
