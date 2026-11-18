#!/usr/bin/env bash
# Full training run: base model -> upsampler -> submission bundle -> test-split generation -> metrics.
#   bash scripts/train_all.bash [domain] [base_minutes] [sr_minutes]
# Each training stage resumes from runs/<domain>/<stage>/last.pt, so re-running continues where it stopped
# (raise the minutes to train longer). Run inside .venv-data (needs torchmetrics, torch-fidelity, open_clip).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
DOMAIN=${1:-flowers}
BASE_MIN=${2:-600}
SR_MIN=${3:-240}
DATA=data/$DOMAIN/final
RUN=runs/$DOMAIN
PY=${PYTHON:-python}
echo "=== base $(date '+%F %T')"
$PY train.py --stage base --data "$DATA" --out "$RUN/base" --bs 32 --lr 1e-4 --min-count 2 \
    --max-minutes "$BASE_MIN" --resume
echo "=== sr $(date '+%F %T')"
$PY train.py --stage sr --data "$DATA" --out "$RUN/sr" --bs 32 --lr 2e-4 --patch 128 \
    --max-minutes "$SR_MIN" --resume
echo "=== export $(date '+%F %T')"
$PY scripts/export_bundle.py --base "$RUN/base/last.pt" --sr "$RUN/sr/last.pt" --out checkpoints/final.pt
echo "=== generate test split $(date '+%F %T')"
rm -rf "$RUN/eval/gen"
$PY test.py --test-prompts "$PWD/$DATA/test_prompts.csv" --output-dir "$PWD/$RUN/eval/gen" --batch-size 1
echo "=== metrics $(date '+%F %T')"
$PY scripts/evaluate.py --gen-dir "$RUN/eval/gen" --data "$DATA" --out "$RUN/eval/metrics.json"
echo "=== done $(date '+%F %T')"
