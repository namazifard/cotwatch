"""Print Table 7 as CSV from a local CoTWatch data directory.

    python -m cotwatch.tables.table_7 DATA

DATA is the released Parquet folder (this table uses labels only).
"""
import argparse
import csv
from pathlib import Path
import sys

from .common import table7

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    args=parser.parse_args(argv)
    rows=list(table7(args.data))
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__=='__main__':
    main()
