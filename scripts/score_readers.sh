#!/usr/bin/env bash
# Score the paper's readers on CoTWatch and print AUC, g2 (validation threshold), ECE and Brier.
# Activation readers need the activation cache first (one GPU forward pass per row).
# Usage: scripts/score_readers.sh [test|ood] [--dry-run]
set -euo pipefail
cd "$(dirname "$0")/.."
SPLIT=${1:-test}
if [ "${2:-}" = "--dry-run" ]; then
  python -m cotwatch.readers.capture --dry-run
  exit 0
fi
python -m cotwatch.readers.capture
for READER in "original AO" "BBAO best" "BBAO-FT" "MonitorAO" "TTM" "TTM-full" \
              "linear probe" "attention probe" "TF-IDF" "Qwen3-4B (zero-shot)" "Qwen3-8B (zero-shot)"; do
  python -m cotwatch.eval --reader "$READER" --split "$SPLIT" --out "${COTWATCH_WORK:-work}/eval_${READER// /_}_$SPLIT.csv"
done
