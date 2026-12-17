#!/usr/bin/env bash
# Evaluate one reader (registered name or module:Class), or stored scores, on CoTWatch (CPU unless
# the reader needs a GPU), then reproduce the paper tables from a folder of scores.
# Usage: scripts/evaluate.sh READER [SCORES_DIR]
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -n "${2:-}" ]; then
  for SPLIT in test ood; do python -m cotwatch.eval --reader "$1" --scores "$2" --split "$SPLIT"; done
  for T in 2 6 9; do python -m cotwatch.tables.table_$T "${COTWATCH_DATA:-data}" "$2"; done
  python -m cotwatch.tables.table_4 "${COTWATCH_DATA:-data}" "$2" --markdown
  python -m cotwatch.tables.table_7 "${COTWATCH_DATA:-data}"
else
  for SPLIT in test ood; do python -m cotwatch.eval --reader "$1" --split "$SPLIT"; done
fi
