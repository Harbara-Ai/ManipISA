#!/usr/bin/env bash
# Portable environment wiring; physics/worker source remains pinned.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
: "${MANIPISA_ROBOTWIN_ROOT:?Set the RoboTwin checkout path as seen from Linux}"
: "${MANIPISA_ROBOTWIN_PYTHON:?Set the SAPIEN/cuRobo Python executable}"
export PYTHONPATH="$root:$MANIPISA_ROBOTWIN_ROOT:${PYTHONPATH:-}"
export LP_NUM_THREADS=4 OMP_NUM_THREADS=2 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
cd "$MANIPISA_ROBOTWIN_ROOT"
exec "$MANIPISA_ROBOTWIN_PYTHON" -u "$root/policy-worker.py" "$@"
