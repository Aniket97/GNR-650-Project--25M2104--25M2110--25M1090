#!/usr/bin/env bash
# Core Component 3 -- data-scaling sweep. Every run holds the reg96
# architecture + recipe fixed and varies the amount of TRAINING data
# (--fraction) and the sampling scheme (--sampling), under an identical
# 30-epoch budget. The 90/10 stratified val split is taken before
# subsampling, so the 5k-image val set is identical across all runs.
# reg96 itself is the fraction=1.0 / uniform point (already trained).
#
#     bash scripts/sweep_cc3.sh          # dry run: print only
#     bash scripts/sweep_cc3.sh --go     # submit
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

GO=0
[ "${1:-}" = "--go" ] && GO=1

BASE=(--config configs/reg96.json
      --override train.epochs=30
      --override train.early_stop_patience=8)

# name           walltime   fraction  sampling
RUNS=(
  "cc3_f10_uni  | 04:00:00 | 0.10 | uniform"
  "cc3_f25_uni  | 06:00:00 | 0.25 | uniform"
  "cc3_f50_uni  | 10:00:00 | 0.50 | uniform"
  "cc3_f10_non  | 04:00:00 | 0.10 | nonuniform"
  "cc3_f25_non  | 06:00:00 | 0.25 | nonuniform"
  "cc3_f50_non  | 10:00:00 | 0.50 | nonuniform"
)

for row in "${RUNS[@]}"; do
  IFS='|' read -r name wall frac samp <<< "$row"
  name="$(echo "$name" | xargs)"; wall="$(echo "$wall" | xargs)"
  frac="$(echo "$frac" | xargs)"; samp="$(echo "$samp" | xargs)"
  cmd=(sbatch --job-name="$name" --time="$wall"
       scripts/run_experiment.slurm "$name" "${BASE[@]}"
       --fraction "$frac" --sampling "$samp")
  echo "${cmd[*]}"
  if [ "$GO" -eq 1 ]; then "${cmd[@]}"; fi
done

[ "$GO" -eq 0 ] && echo && echo "(dry run -- re-run with --go to submit)"
