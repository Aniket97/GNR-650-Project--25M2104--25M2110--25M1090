#!/bin/bash
# Train the from-scratch ViT on the provided 100-class ImageFolder dataset
# (data/train) on a GPU node. Submit from the repo root:
#
#     sbatch scripts/train_prajna.slurm [CONFIG]
#
# CONFIG defaults to configs/baseline.json. The checkpoint / history / log
# names are derived from the config basename, e.g.
#     sbatch --time=18:00:00 --job-name=vit_reg128 \
#            scripts/train_prajna.slurm configs/reg128.json
# writes checkpoints/vit_reg128.npz + checkpoints/vit_reg128_history.json.
# (#SBATCH --time / --job-name can be overridden on the sbatch CLI.)
#
# The from-scratch NumPy forward/backward is far too slow on CPU for a full
# run over 45k images (~1-2 img/s on the shared login node), so this runs
# on a GPU node with the CuPy (GPU) array backend -- a drop-in NumPy-API
# array library, no NN layers / no autodiff, within the assignment's
# "NumPy and other general-purpose numerical libraries" + explicit CUDA
# allowance. The job aborts early if a working GPU backend didn't come up,
# rather than silently crawling along on CPU for days.
#SBATCH --job-name=vit_train
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=18:00:00
#SBATCH --output=checkpoints/vit_train.%J.out
#SBATCH --error=checkpoints/vit_train.%J.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

CONFIG="${1:-configs/baseline.json}"
NAME="$(basename "${CONFIG%.json}")"
OUT="checkpoints/vit_${NAME}.npz"
HIST="checkpoints/vit_${NAME}_history.json"

echo "Job $SLURM_JOB_ID on $(hostname) -- $(date)"
echo "Config: $CONFIG  ->  $OUT"
nvidia-smi || true

# Keep BLAS from oversubscribing the 8 allocated cores (also helps the
# threaded image-cache decode share nicely).
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

# --- dependencies -----------------------------------------------------
# The a40 compute nodes have NO outbound network, so setup.bash's pip
# installs cannot run here. numpy / pillow / tqdm / matplotlib and
# cupy-cuda12x (+ the nvidia-*-cu12 runtime wheels -- the node driver is
# CUDA 12.8) were already installed into this Python on the login node;
# just report what's importable.
python - <<'PY'
import importlib
for m in ("numpy", "PIL", "tqdm", "cupy"):
    try:
        mod = importlib.import_module(m)
        print(f"  {m}: {getattr(mod, '__version__', 'ok')}")
    except Exception as e:
        print(f"  {m}: MISSING ({e})")
PY

# --- verify the GPU backend is actually live ---------------------------
python - <<'PY'
import sys
sys.path.insert(0, "src")
from vit.backend import backend_name, using_gpu, cupy_disabled_reason
print("Array backend:", backend_name())
if not using_gpu():
    print("ERROR: CuPy GPU backend not usable:", cupy_disabled_reason())
    print("Refusing to run a full training on CPU. Fix CuPy on this node and resubmit.")
    sys.exit(1)
PY

# --- train ------------------------------------------------------------
python train.py \
    --data-path data/train \
    --config "$CONFIG" \
    --output "$OUT" \
    --history-out "$HIST" \
    --log-every 50

echo "Done -- $(date)"
