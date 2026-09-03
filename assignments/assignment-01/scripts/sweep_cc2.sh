#!/usr/bin/env bash
# Core Component 2 -- model-capacity sweep. Every run holds the reg96 recipe
# fixed and varies ONE architectural axis, under an identical 30-epoch
# budget (early stop patience 8). Prints the sbatch commands; pass --go to
# actually submit them.
#
#     bash scripts/sweep_cc2.sh          # dry run: print only
#     bash scripts/sweep_cc2.sh --go     # submit
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

GO=0
[ "${1:-}" = "--go" ] && GO=1

BASE=(--config configs/reg96.json
      --override train.epochs=30
      --override train.early_stop_patience=8)

# name            walltime   axis override
RUNS=(
  "cc2_depth2    | 10:00:00 | --override model.depth=2"
  "cc2_depth12   | 18:00:00 | --override model.depth=12"
  "cc2_dim96     | 10:00:00 | --override model.embed_dim=96"
  "cc2_dim384    | 24:00:00 | --override model.embed_dim=384"
  "cc2_heads12   | 12:00:00 | --override model.num_heads=12"
)
# reg96 itself is the depth6 / dim192 / heads6 centre point (already trained).

for row in "${RUNS[@]}"; do
  IFS='|' read -r name wall extra <<< "$row"
  name="$(echo "$name" | xargs)"; wall="$(echo "$wall" | xargs)"
  cmd=(sbatch --job-name="$name" --time="$wall"
       scripts/run_experiment.slurm "$name" "${BASE[@]}" $extra)
  echo "${cmd[*]}"
  if [ "$GO" -eq 1 ]; then "${cmd[@]}"; fi
done

[ "$GO" -eq 0 ] && echo && echo "(dry run -- re-run with --go to submit)"
