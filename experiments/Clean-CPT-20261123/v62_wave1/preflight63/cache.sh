#!/bin/bash
set -eu
py=../../../../../envs/meddinov3/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
u=$1
shift
for item in "$@"; do
 IFS=: read -r model key style <<< "$item"
 name=map_${model}_${key}_$style
 test ! -e "$name" || continue
 nvidia-smi -i "$u" --query-gpu=uuid,memory.used --format=csv
 test "$(nvidia-smi -i "$u" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 400
 test -z "$(nvidia-smi -i "$u" --query-compute-apps=pid --format=csv,noheader)"
 CUDA_VISIBLE_DEVICES=$u "$py" -Bu cache.py "$key" "$name" "$model" "$style" >"$name.log" 2>&1
done
