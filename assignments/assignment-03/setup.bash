#!/bin/bash
# Creates ./.venv with PyTorch (CUDA build picked from the NVIDIA driver) and the runtime packages that
# test.py needs. Safe to run again: an existing working environment is reused.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE" || exit 1
log() { echo "[setup] $*"; }

# ---- python interpreter (>=3.9) ------------------------------------------------------------
PYBIN="${PYTHON:-}"
if [ -z "$PYBIN" ]; then
  for c in python3.12 python3.11 python3.10 python3.13 python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>/dev/null; then PYBIN="$c"; break; fi
  done
fi
[ -n "$PYBIN" ] || { log "ERROR: no python >= 3.9 found"; exit 1; }
log "python: $("$PYBIN" --version 2>&1) ($PYBIN)"

# ---- virtual environment ---------------------------------------------------------------------
# Stock Ubuntu/Debian ship Python without ensurepip (package python3-venv), so a plain `-m venv` fails
# there and `pip install --user` is blocked by PEP 668. In that case we create the venv without pip and
# bootstrap pip with the official get-pip.py; virtualenv and a user-site install are the last resorts.
make_venv() {
  "$PYBIN" -m venv .venv >/dev/null 2>&1 && return 0
  rm -rf .venv
  if "$PYBIN" -m venv --without-pip .venv >/dev/null 2>&1; then
    log "python3-venv is missing; bootstrapping pip with get-pip.py"
    .venv/bin/python -c 'import urllib.request; urllib.request.urlretrieve("https://bootstrap.pypa.io/get-pip.py", ".venv/get-pip.py")' \
      && .venv/bin/python .venv/get-pip.py -q --no-input && return 0
  fi
  rm -rf .venv
  "$PYBIN" -m pip install --user -q virtualenv >/dev/null 2>&1 && "$PYBIN" -m virtualenv -q .venv >/dev/null 2>&1 && return 0
  rm -rf .venv
  return 1
}
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then  # missing, or left broken by an earlier run
  rm -rf .venv
  make_venv
fi
if [ -x .venv/bin/python ]; then
  PY="$HERE/.venv/bin/python"
else
  log "WARNING: could not create a venv; installing into the user site of $PYBIN"
  PY="$PYBIN"; export PIP_USER=1 PIP_BREAK_SYSTEM_PACKAGES=1
fi
# Arrays, not strings, so the commands still work when the repository path contains spaces.
PIP=("$PY" -m pip --disable-pip-version-check)
PIPOPT=(--no-input --retries 5 --timeout 60)
"${PIP[@]}" install -q "${PIPOPT[@]}" --upgrade pip >/dev/null 2>&1 || true

# ----  choose torch build from the NVIDIA driver ------------------------------------------------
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

have_torch() { "$PY" -c "import torch" >/dev/null 2>&1; }
if ! have_torch; then
  for t in "$TAG" cpu; do
    log "installing torch 2.9.1 ($t) ..."
    "${PIP[@]}" install -q "${PIPOPT[@]}" torch==2.9.1 --index-url "https://download.pytorch.org/whl/$t" && have_torch && break
    log "  pinned install failed, trying unpinned ($t) ..."
    "${PIP[@]}" install -q "${PIPOPT[@]}" torch --index-url "https://download.pytorch.org/whl/$t" && have_torch && break
  done
fi
if ! have_torch; then
  log "falling back to default PyPI torch"
  "${PIP[@]}" install -q "${PIPOPT[@]}" torch
fi
have_torch || { log "ERROR: torch could not be installed"; exit 1; }

# ----  remaining runtime dependencies --------------------------------------------------------------
"${PIP[@]}" install -q "${PIPOPT[@]}" -r requirements.txt || { log "ERROR: requirements install failed"; exit 1; }

# ----  self-check (never fatal for CUDA problems: test.py falls back to CPU) -----------------------
[ -f checkpoints/final.pt ] || log "WARNING: checkpoints/final.pt is missing!"
"$PY" - <<'PYEOF'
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
