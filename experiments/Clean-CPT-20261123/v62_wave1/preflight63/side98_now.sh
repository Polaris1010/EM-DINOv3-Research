#!/bin/bash
set -eu
test "$(hostname)" = mira-4090-8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=../../../../../envs/meddinov3/bin/python

export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
trial(){
 until test "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 14336;do sleep 30;done
 "$py" -Bu "$@"
}
trial calibrate5.py night95/T1 Clean-C1_100k >night95/T1.log 2>&1 || echo T1_FAILED
trial tri_smoke.py night95/tri Clean-C1_100k >night95/tri.log 2>&1 || echo TRI_FAILED
trial grl.py cuda >night95/grl.log 2>&1
touch night95/GRL.PASS
