#!/usr/bin/env bash
# Train MonitorAO (one GPU; 4,500 steps of 64 rows). Requires the encoded mixture, see README.
# Usage: scripts/train_monitorao.sh SOURCES.yaml [--dry-run]
set -euo pipefail
cd "$(dirname "$0")/.."
W=${COTWATCH_WORK:-work}
python -m cotwatch.train.monitorao_mixture --config configs/training/monitorao.json --sources "$1" \
    --out "$W/mixture/monitorao.jsonl" ${2:-}
[ "${2:-}" = "--dry-run" ] && exit 0
python -m cotwatch.train.monitorao_train --config configs/training/monitorao.json \
    --data "$W/mixture/monitorao.jsonl" --output "$W/runs/monitorao"
