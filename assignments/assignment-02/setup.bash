#!/bin/bash
# GNR650 Assignment 2 - environment setup (run once by the TA after cloning, before test.py).
#  * creates ./.venv, picks the torch wheel that matches the machine's NVIDIA driver (CUDA 13.x -> cu130)
#  * falls back to other wheels / CPU build if something fails, and never leaves a half-working env silently
#  * model weights are inside the repo (checkpoints/final.pt) - nothing to download
# Overrides (optional): PYTHON=<python exe>   TORCH_CUDA_TAG=cu130|cu128|cu126|cpu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE" || exit 1
log() { echo "[setup] $*"; }

# ---- 1. python interpreter (>=3.9) ------------------------------------------------------------
PYBIN="${PYTHON:-}"
if [ -z "$PYBIN" ]; then
  for c in python3.12 python3.11 python3.10 python3.13 python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>/dev/null; then PYBIN="$c"; break; fi
  done
fi
[ -n "$PYBIN" ] || { log "ERROR: no python >= 3.9 found"; exit 1; }
log "python: $($PYBIN --version 2>&1) ($PYBIN)"

# ---- 2. virtual environment (fallbacks: virtualenv, then user-site install) ---------------------
PIPCMD=""
if [ ! -x .venv/bin/python ]; then
  "$PYBIN" -m venv .venv 2>/dev/null || { rm -rf .venv; "$PYBIN" -m pip install --user -q virtualenv 2>/dev/null && "$PYBIN" -m virtualenv .venv 2>/dev/null; } || rm -rf .venv
fi
if [ -x .venv/bin/python ]; then
  PY="$HERE/.venv/bin/python"; PIPCMD="$PY -m pip"
else
  log "WARNING: could not create a venv; installing into the user site of $PYBIN"
  PY="$PYBIN"; PIPCMD="$PYBIN -m pip --disable-pip-version-check"; export PIP_USER=1
fi
PIPOPT="--no-input --retries 5 --timeout 60"
$PIPCMD install -q $PIPOPT --upgrade pip >/dev/null 2>&1 || true

# ---- 3. choose torch build from the NVIDIA driver ------------------------------------------------
detect_tag() {
  if [ -n "${TORCH_CUDA_TAG:-}" ]; then echo "$TORCH_CUDA_TAG"; return; fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    v="$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: *[0-9]*\.[0-9]*' | head -1 | grep -o '[0-9]*\.[0-9]*')"
    if [ -n "$v" ]; then
      major="${v%%.*}"; minor="${v##*.}"
      if   [ "$major" -ge 13 ]; then echo cu130
      elif [ "$major" -eq 12 ] && [ "$minor" -ge 8 ]; then echo cu128
      elif [ "$major" -eq 12 ]; then echo cu126
      else echo cpu; fi
      return
    fi
  fi
  echo cu130        # assignment states the target machine has CUDA 13.x
}
TAG="$(detect_tag)"
log "driver-based torch build: $TAG"

have_torch() { $PY -c "import torch" >/dev/null 2>&1; }
if ! have_torch; then
  for t in "$TAG" cpu; do
    log "installing torch 2.9.1 ($t) ..."
    $PIPCMD install -q $PIPOPT torch==2.9.1 --index-url "https://download.pytorch.org/whl/$t" && have_torch && break
    log "  pinned install failed, trying unpinned ($t) ..."
    $PIPCMD install -q $PIPOPT torch --index-url "https://download.pytorch.org/whl/$t" && have_torch && break
  done
fi
if ! have_torch; then
  log "falling back to default PyPI torch"
  $PIPCMD install -q $PIPOPT torch
fi
have_torch || { log "ERROR: torch could not be installed"; exit 1; }

# ---- 4. remaining runtime dependencies --------------------------------------------------------------
$PIPCMD install -q $PIPOPT -r requirements.txt || { log "ERROR: requirements install failed"; exit 1; }

# ---- 5. self-check (never fatal for CUDA problems: test.py falls back to CPU) -----------------------
[ -f checkpoints/final.pt ] || log "WARNING: checkpoints/final.pt is missing!"
$PY - <<'PYEOF'
import sys, torch, numpy, PIL
print("[setup] torch", torch.__version__, "| built for CUDA", torch.version.cuda, "| numpy", numpy.__version__)
try:
    ok = torch.cuda.is_available()
    print("[setup] cuda available:", ok, (torch.cuda.get_device_name(0) if ok else ""))
    if ok:
        x = torch.randn(8, 3, 32, 32, device="cuda"); y = torch.nn.functional.conv2d(x, torch.randn(4, 3, 3, 3, device="cuda")); y.sum().item()
        print("[setup] GPU conv test OK")
except Exception as e:
    print("[setup] GPU not usable (", str(e)[:120], ") -> test.py will use the CPU")
PYEOF
log "setup done"
exit 0
