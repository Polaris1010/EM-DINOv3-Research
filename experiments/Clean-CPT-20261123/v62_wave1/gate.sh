#!/bin/bash
set -eu
cd "$(dirname "$0")"
while tmux has-session -t '=v62_plan2' 2>/dev/null; do sleep 30; done
grep -qx EXPORT_COMPLETE plan2.log || { echo EXPORT_NOT_VERIFIED; exit 1; }
u=GPU-034103d3-12db-81f4-99c2-d460723b1ddb
test "$(hostname)" = mira-4090-8
test ! -e smoke.log
while [ "$(nvidia-smi -i "$u" --query-gpu=memory.used --format=csv,noheader,nounits)" -ge 500 ] || [ -n "$(nvidia-smi -i "$u" --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done
export CUDA_VISIBLE_DEVICES=$u OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec ../../../frontier_baselines_20261202/envs/nnunet/bin/python -Bu bc_smoke.py >smoke.log 2>&1
