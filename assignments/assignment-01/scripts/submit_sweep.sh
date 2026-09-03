#!/usr/bin/env bash
# Cap-aware submitter for the CC2 + CC3 sweep. The a40 QOS allows only 6
# queued+running jobs per user (3 running), so the full sweep can't be
# submitted at once. This script submits as many *not-yet-done, not-yet-
# queued* sweep runs as currently fit under the cap, then exits. Re-run it
# (manually, or from a loop / cron) as running jobs finish and free slots.
#
#     bash scripts/submit_sweep.sh          # print status + submit what fits
#     bash scripts/submit_sweep.sh --dry    # status only, submit nothing
#     watch -n 900 'bash scripts/submit_sweep.sh'   # trickle every 15 min
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CAP=6
DRY=0
[ "${1:-}" = "--dry" ] && DRY=1

BASE="--config configs/reg96.json --override train.epochs=30 --override train.early_stop_patience=8"

# name          walltime   train.py args
RUNS=(
  "cc2_centre   |10:00:00|$BASE"
  "cc2_depth2   |10:00:00|$BASE --override model.depth=2"
  "cc2_depth12  |18:00:00|$BASE --override model.depth=12"
  "cc2_dim96    |10:00:00|$BASE --override model.embed_dim=96"
  "cc2_dim384   |24:00:00|$BASE --override model.embed_dim=384"
  "cc2_heads12  |12:00:00|$BASE --override model.num_heads=12"
  "cc3_f10_uni  |04:00:00|$BASE --fraction 0.10 --sampling uniform"
  "cc3_f25_uni  |06:00:00|$BASE --fraction 0.25 --sampling uniform"
  "cc3_f50_uni  |10:00:00|$BASE --fraction 0.50 --sampling uniform"
  "cc3_f10_non  |04:00:00|$BASE --fraction 0.10 --sampling nonuniform"
  "cc3_f25_non  |06:00:00|$BASE --fraction 0.25 --sampling nonuniform"
  "cc3_f50_non  |10:00:00|$BASE --fraction 0.50 --sampling nonuniform"
)

qnames="$(squeue --me -h -o '%j' 2>/dev/null || true)"
if ! squeue --me -h >/dev/null 2>&1; then
  echo "squeue unavailable (SLURM down?) -- not submitting this pass"
  echo "PENDING (scheduler unreachable)"
  exit 0
fi
used="$(squeue --me -h 2>/dev/null | grep -c . || true)"
free=$(( CAP - used ))
echo "queued/running: $used / $CAP   free slots: $free"

submitted=0
for row in "${RUNS[@]}"; do
  IFS='|' read -r name wall args <<< "$row"
  name="$(echo "$name" | xargs)"
  if [ -f "checkpoints/${name}_history.json" ]; then
    echo "  done    $name"; continue
  fi
  if grep -qx "$name" <<< "$qnames"; then
    echo "  queued  $name"; continue
  fi
  if [ "$DRY" -eq 1 ] || [ "$free" -le 0 ]; then
    echo "  PENDING $name  (no free slot)"; continue
  fi
  echo "  SUBMIT  $name"
  # shellcheck disable=SC2086
  sbatch --job-name="$name" --time="$wall" scripts/run_experiment.slurm "$name" $args
  free=$(( free - 1 )); submitted=$(( submitted + 1 ))
done
echo "submitted $submitted job(s) this pass"
