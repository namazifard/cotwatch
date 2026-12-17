#!/usr/bin/env bash
# Train TTM and TTM-full (three GPUs each; 1,035 steps of 64 rows) from the encoded MonitorAO mixture.
# Usage: scripts/train_ttm.sh [--dry-run]
set -euo pipefail
cd "$(dirname "$0")/.."
W=${COTWATCH_WORK:-work}
python -m cotwatch.train.ttm_data --mixture "$W/mixture/monitorao.jsonl" --config configs/training/ttm.json --out "$W/mixture/ttm" ${1:-}
python -m cotwatch.train.ttm_data --mixture "$W/mixture/monitorao.jsonl" --config configs/training/ttm_full.json --out "$W/mixture/ttm_full" --full ${1:-}
[ "${1:-}" = "--dry-run" ] && exit 0
torchrun --nproc_per_node 3 -m cotwatch.train.ttm_train --config configs/training/ttm.json --data "$W/mixture/ttm" --output "$W/runs/ttm"
torchrun --nproc_per_node 3 -m cotwatch.train.ttm_train --config configs/training/ttm_full.json --data "$W/mixture/ttm_full" --output "$W/runs/ttm_full"
