#!/usr/bin/env bash
# Installs the (small) set of dependencies needed to run train.py / test.py.
#
# IMPORTANT: the grading procedure runs `bash setup.bash` and `python test.py`
# as two separate commands, so setup.bash intentionally does NOT create/
# activate a venv (that would not persist into the next command). Instead it
# installs straight into whatever `python`/`pip` is already on PATH.
#
# Usage: bash setup.bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Pick the first candidate that is a real, runnable interpreter -- `command
# -v` alone isn't enough on Windows, where `python3` / `python` can resolve
# to a Microsoft Store "App execution alias" stub that exits nonzero and
# prints an install nag instead of actually running Python.
PYTHON_BIN=""
for candidate in "${PYTHON_BIN_OVERRIDE:-}" python3 python; do
  [ -n "$candidate" ] || continue
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import sys" >/dev/null 2>&1; then
    PYTHON_BIN="$candidate"
    break
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "Could not find a working Python interpreter (tried python3, python)." >&2
  echo "Set PYTHON_BIN_OVERRIDE=/path/to/python and re-run if Python is installed elsewhere." >&2
  exit 1
fi

echo "Using interpreter: $("$PYTHON_BIN" --version 2>&1) ($(command -v "$PYTHON_BIN"))"

"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install -r "$SCRIPT_DIR/requirements.txt"

# --- Optional GPU acceleration (CuPy) -------------------------------------
# Purely a NumPy-compatible array-library swap for speed (see
# src/vit/backend.py) -- no neural-network/autodiff functionality, and the
# code auto-falls-back to NumPy if this isn't installed or isn't usable. The
# right wheel name depends on the local CUDA major version, so we detect it
# from `nvidia-smi` and try the matching `cupy-cudaXXx` package. Any failure
# here (no GPU, offline, version mismatch, ...) is intentionally non-fatal.
if [ "${VIT_DISABLE_CUPY:-0}" != "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
  CUDA_MAJOR="$(nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: [0-9]+' | grep -oE '[0-9]+' | head -1)"
  if [ -n "$CUDA_MAJOR" ]; then
    CUPY_PKG="cupy-cuda${CUDA_MAJOR}x"
    echo "NVIDIA GPU detected (driver CUDA ${CUDA_MAJOR}.x); attempting optional install: $CUPY_PKG"
    "$PYTHON_BIN" -m pip install "$CUPY_PKG" \
      && echo "$CUPY_PKG installed." \
      || echo "Could not install $CUPY_PKG (no matching wheel / no toolkit) -- will use NumPy (CPU) at runtime."
  fi
else
  echo "No NVIDIA GPU detected (or VIT_DISABLE_CUPY=1) -- using NumPy (CPU) backend."
fi

echo "Setup complete."
