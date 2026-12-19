#!/usr/bin/env bash
# Create the Python environment. Run once from the repo root, on a machine with internet:
#   bash scripts/setup_env.sh
#
# Options (environment variables):
#   VENV_DIR       where to create it (default: .venv in the repo)
#   PYTHON_BIN     python used to create it (default: python3; needs 3.10 or newer)
#   TORCH_INDEX    pip index for PyTorch (default: CUDA 12.8 wheels, which B200 GPUs need)
#   SKIP_TORCH=1   do not install PyTorch (use the one your cluster provides)
#   VENV_SYSTEM=1  let the environment see system packages (use together with SKIP_TORCH=1)
set -euo pipefail
cd "$(dirname "$0")/.."

VENV_DIR="${VENV_DIR:-$PWD/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  if [ "${VENV_SYSTEM:-0}" = "1" ]; then
    "$PYTHON_BIN" -m venv --system-site-packages "$VENV_DIR"
  else
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi
fi
PY="$VENV_DIR/bin/python"

"$PY" -m pip install --upgrade pip
if [ "${SKIP_TORCH:-0}" != "1" ]; then
  "$PY" -m pip install torch --index-url "$TORCH_INDEX"
fi
"$PY" -m pip install -r requirements.txt

"$PY" - <<'EOF'
import sys
import numpy, torch, transformers, peft, accelerate
print("python      ", sys.version.split()[0])
print("torch       ", torch.__version__, "| CUDA available:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
print("transformers", transformers.__version__, "| peft", peft.__version__, "| accelerate", accelerate.__version__, "| numpy", numpy.__version__)
if not torch.cuda.is_available():
    print("NOTE: no GPU visible here. That is fine on a login node; check again inside the job.")
EOF

echo
echo "Environment ready: $PY"
echo "configs/tonight.env picks it up automatically when it is at .venv in the repo."
echo "If you created it elsewhere, run:  export PYTHON=$PY"
