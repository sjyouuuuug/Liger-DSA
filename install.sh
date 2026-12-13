#!/usr/bin/env bash
# Run on the target machine, outside the shared submission gateway.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
HARDWARE="${1:-}"
if [[ "$HARDWARE" != h200 && "$HARDWARE" != gb200 ]]; then
    echo "Usage: bash install.sh {h200|gb200} [venv-directory]" >&2
    exit 2
fi
VENV="${2:-$ROOT/.venv}"
PYTHON="${LIGER_PYTHON:-python3.11}"
TORCH_INDEX="${LIGER_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Use Python 3.11 for the recorded runtime"'
"$PYTHON" "$ROOT/scripts/verify_release.py"
if [[ ! -x "$VENV/bin/python" ]]; then
    if [[ -e "$VENV" ]]; then
        echo "Target exists without a usable Python environment: $VENV" >&2
        exit 2
    fi
    "$PYTHON" -m venv "$VENV"
fi
PY="$VENV/bin/python"
"$PY" -m pip install 'pip>=24' 'setuptools==81.0.0' wheel
"$PY" -m pip install --index-url "$TORCH_INDEX" 'torch==2.11.0'
"$PY" -m pip install -r "$ROOT/requirements.txt"
"$PY" -m pip install --no-deps --no-build-isolation -e "$ROOT"
"$PY" -m pip check
"$PY" "$ROOT/scripts/check_environment.py" --hardware "$HARDWARE"
echo "Installed LIGER. Activate $VENV/bin/activate before use."
echo "Installation checks passed. Kernel correctness and performance still require GPU validation."
