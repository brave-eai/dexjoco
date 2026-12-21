#!/usr/bin/env bash
# Use Isaac Sim's library setup with the existing isolated IsaacLab environment.
# Run inside the evaluation container; the host LeRobot interpreter is separate.
set -euo pipefail
export ISAACSIM_PATH="${ISAACSIM_PATH:-/isaac-sim}"
sim_venv="${DEXJOCO_SIM_VENV:-/work/venv}"
sim_shims="${DEXJOCO_SIM_SHIMS:-/work/runtime_shims}"
export PYTHONEXE="$sim_venv/bin/python"
export PYTHONPATH="$sim_shims:$sim_venv/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
exec "$ISAACSIM_PATH/python.sh" "$@"
