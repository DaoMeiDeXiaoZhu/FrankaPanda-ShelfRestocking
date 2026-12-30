#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=glfw
if [[ -x .venv/bin/python ]]; then
  exec .venv/bin/python -B 01_仿真与数采/franka_emika_panda/ik_expert_v2/show_mujoco.py "$@"
fi
exec python3 -B 01_仿真与数采/franka_emika_panda/ik_expert_v2/show_mujoco.py "$@"
