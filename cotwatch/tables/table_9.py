"""Print Table 9 as CSV from a local CoTWatch data directory.

    python -m cotwatch.tables.table_9 DATA SCORES

DATA is the released Parquet folder; SCORES is a folder of {split}.parquet reader scores
(columns: prefix_id, reader, task, language, condition, score, frozen_threshold, ao_control).
"""
import argparse
import csv
from pathlib import Path
import sys

from .common import EvaluationFiles, table9

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('local_predictions',type=Path,help='Directory of predictions produced by running the readers')
    args=parser.parse_args(argv)
    rows=list(table9(args.data,evaluation=EvaluationFiles(args.local_predictions)))
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__=='__main__':
    main()
