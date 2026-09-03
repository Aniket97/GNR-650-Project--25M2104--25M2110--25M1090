#!/bin/bash
# Run the required evaluation entry point (test.py) on a GPU node, against
# a given ImageFolder test directory. Defaults to the symlink stand-in
# test set built by scripts/make_fake_test.py -- use this to confirm
# test.py runs end-to-end and well within the 1-hour inference budget.
#
#     sbatch scripts/eval_prajna.slurm [<abs-path-to-test-dir>]
#SBATCH --job-name=vit_eval
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=checkpoints/vit_eval.%J.out
#SBATCH --error=checkpoints/vit_eval.%J.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

TEST_PATH="${1:-$SLURM_SUBMIT_DIR/data/fake_test}"
echo "Job $SLURM_JOB_ID on $(hostname) -- $(date)"
echo "Test path: $TEST_PATH"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

python - <<'PY'
import sys; sys.path.insert(0, "src")
from vit.backend import backend_name, using_gpu, cupy_disabled_reason
print("Array backend:", backend_name())
if not using_gpu():
    print("WARNING: running the eval on CPU:", cupy_disabled_reason())
PY

python test.py --test-path "$TEST_PATH"
echo "Done -- $(date)"
