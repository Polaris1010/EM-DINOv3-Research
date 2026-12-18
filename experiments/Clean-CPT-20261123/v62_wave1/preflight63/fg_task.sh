#!/bin/bash
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=$2
case $1 in
 1) tasks="FG0:on:muller21_high_c1 FG0:off:jiang25_vol2";;
 2) tasks="FG1:on:muller21_high_c1 FG1:off:jiang25_vol2";;
 3) tasks="FG0:off:muller21_high_c1 FG1:off:muller21_high_c1 FG0:on:jiang25_vol2 FG1:on:jiang25_vol2";;
esac
for t in $tasks;do
 IFS=: read -r arm mode volume <<< "$t"
 name=${arm}_${mode}_$volume
 nvidia-smi -i "$2" --query-gpu=index,memory.used --format=csv
 test "$(nvidia-smi -i "$2" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 400
 test -z "$(nvidia-smi -i "$2" --query-compute-apps=pid --format=csv,noheader)"
 test ! -e "$name.log"
 ../../../../../envs/meddinov3/bin/python -Bu fgvolume.py "$volume" "$name" "$arm" "$mode" >"$name.log" 2>&1
done
