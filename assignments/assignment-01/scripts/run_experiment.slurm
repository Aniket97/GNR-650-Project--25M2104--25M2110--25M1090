#!/bin/bash
# Named training run for the CC2 / CC3 sweeps. Submit from the repo root:
#
#     sbatch --job-name=<name> scripts/run_experiment.slurm <name> <extra train.py args...>
#
# e.g.
#     sbatch --job-name=cc2_depth12 scripts/run_experiment.slurm cc2_depth12 \
#            --config configs/reg96.json --override model.depth=12 \
#            --override train.epochs=30 --override train.early_stop_patience=8
#
# writes checkpoints/<name>.npz + checkpoints/<name>_history.json (+ the
# SLURM log at checkpoints/run_<name>.<jobid>.out/.err). Runs on the a40
# GPU partition with the CuPy backend and aborts early if that backend
# didn't come up (see scripts/train_prajna.slurm for the rationale).
#SBATCH --job-name=vit_run
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=18:00:00
#SBATCH --output=checkpoints/run_%x.%J.out
#SBATCH --error=checkpoints/run_%x.%J.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

if [ "$#" -lt 1 ]; then
  echo "usage: sbatch --job-name=<name> $0 <name> <extra train.py args...>" >&2
  exit 2
fi
NAME="$1"; shift
OUT="checkpoints/${NAME}.npz"
HIST="checkpoints/${NAME}_history.json"

echo "Job $SLURM_JOB_ID ($NAME) on $(hostname) -- $(date)"
echo "train.py extra args: $*"
echo "output: $OUT"
nvidia-smi || true

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

python - <<'PY'
import sys
sys.path.insert(0, "src")
from vit.backend import backend_name, using_gpu, cupy_disabled_reason
print("Array backend:", backend_name())
if not using_gpu():
    print("ERROR: CuPy GPU backend not usable:", cupy_disabled_reason())
    print("Refusing to run on CPU. Fix CuPy on this node and resubmit.")
    sys.exit(1)
PY

python train.py \
    --data-path data/train \
    --output "$OUT" \
    --history-out "$HIST" \
    --log-every 50 \
    "$@"

echo "Done ($NAME) -- $(date)"
