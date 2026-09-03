#!/usr/bin/env bash
# Bonus B2 -- compute-efficient design. Hold the reg96 recipe fixed, cut
# FLOPs via the MLP (59% of per-block MACs) with mlp_ratio and mlp_ratio x
# depth combos. Same 30-epoch budget as the CC2 sweep. Prints the sbatch
# commands; --go submits (respecting the 6-job QOS cap yourself / via
# repeated runs).
#
#     bash scripts/sweep_bonus.sh          # dry run
#     bash scripts/sweep_bonus.sh --go     # submit what fits
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

GO=0
[ "${1:-}" = "--go" ] && GO=1
CAP=6
used=$(squeue --me -h 2>/dev/null | grep -c . || true)
free=$(( CAP - used ))
echo "queued/running: $used / $CAP   free: $free"

BASE="--config configs/reg96.json --override train.epochs=30 --override train.early_stop_patience=8"

# name           walltime   overrides
RUNS=(
  "bonus_mlp3     |10:00:00|--override model.mlp_ratio=3.0"
  "bonus_mlp2     |10:00:00|--override model.mlp_ratio=2.0"
  "bonus_mlp3_d4  |08:00:00|--override model.mlp_ratio=3.0 --override model.depth=4"
  "bonus_mlp2_d8  |14:00:00|--override model.mlp_ratio=2.0 --override model.depth=8"
)

for row in "${RUNS[@]}"; do
  IFS='|' read -r name wall extra <<< "$row"
  name="$(echo "$name" | xargs)"; wall="$(echo "$wall" | xargs)"
  if [ -f "checkpoints/${name}_history.json" ]; then echo "  done   $name"; continue; fi
  if squeue --me -h -o '%j' | grep -Fxq "$name"; then echo "  queued $name"; continue; fi
  cmd=(sbatch --job-name="$name" --time="$wall" scripts/run_experiment.slurm "$name" $BASE $extra)
  if [ "$GO" -eq 1 ] && [ "$free" -gt 0 ]; then
    echo "  SUBMIT $name"; "${cmd[@]}"; free=$(( free - 1 ))
  else
    echo "${cmd[*]}"
  fi
done
[ "$GO" -eq 0 ] && echo && echo "(dry run -- re-run with --go)"
