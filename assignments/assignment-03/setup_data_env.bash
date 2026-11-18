#!/usr/bin/env bash
# Virtual environment for the data-curation pipeline (separate from the submission's setup.bash).
#   bash setup_data_env.bash            -> ./.venv-data
#   VENV=/path/to/env PYTHON=python3.11 bash setup_data_env.bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=${PYTHON:-python3}
VENV=${VENV:-.venv-data}
[ -d "$VENV" ] || "$PY" -m venv "$VENV"
"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet -r requirements-data.txt
"$VENV/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "activate with: source $VENV/bin/activate"
