#!/bin/bash
set -eu
test "$(hostname)" = mira-4090-8
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
export GPU_INDEX=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
run(){
 until test "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 7168;do sleep 30;done
 ../../../../../envs/meddinov3/bin/python -Bu day_probe.py "$1" probe >"w3_day/probes/$1.log" 2>&1
}
for tag in C00_30000 C10_30000 C01-aug_30000 C01-aug_10000;do run "$tag";done
for a in C01 C11;do
 until test -s w3_day/$a/formal/checkpoints/step000030000/COMPLETE.json;do sleep 60;done
 run "${a}_30000"
done
