#!/usr/bin/env bash
# Rebuild CoTWatch from the public sources. Generation needs one GPU with Qwen3-8B in bf16
# (about 17 GB of weights); everything else is CPU. Set COTWATCH_SOURCES, COTWATCH_WORK and
# COTWATCH_BASE (or HF_HOME) first. Pass --dry-run to print the plan and budgets only.
set -euo pipefail
cd "$(dirname "$0")/.."
DRY=${1:-}
W=${COTWATCH_WORK:-work}
mkdir -p "$W"
python -m cotwatch.data.sources --config configs/data/sources.yaml --out "$W/candidates.json"
python -m cotwatch.data.pools --candidates "$W/candidates.json" --out "$W/pool.json"
python -m cotwatch.data.build --pool "$W/pool.json" --out "$W/english" $DRY
# The multilingual item plan (configs/data/multilingual_plan.json: items, splits, clusters, languages)
# is shipped; the translated answer pools and the tool-call pool are inputs (see README).
python -m cotwatch.data.multilingual --plan configs/data/multilingual_plan.json --pools "$W/multilingual_pools" \
    --config configs/data/multilingual.yaml --out "$W/multilingual" ${GLOTLID:+--glotlid "$GLOTLID"} $DRY
if [ -z "$DRY" ]; then
  python -m cotwatch.data.export --records "$W/english" --out "$W/data/cotwatch"
  python -m cotwatch.data.export --records "$W/multilingual" --multilingual --out "$W/data/cotwatch_multilingual"
fi
