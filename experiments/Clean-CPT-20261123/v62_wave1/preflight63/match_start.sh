#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=20261014
export GPU_INDEX=$1
tag=$2
case "$(hostname):$GPU_INDEX" in mira-4090-8:0|mira-4090-5:[0123]) ;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)
p=w3_day/matched/$tag
if [[ $tag == C01_30000 || $tag == C11_30000 ]];then
 until test -s "w3_day/${tag%_*}/formal/checkpoints/step000030000/COMPLETE.json";do sleep 60;done
fi
mkdir "$p"
for stage in smoke formal eval; do
 until test "$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 6500;do sleep 45;done
 date -Is
 echo "$tag $stage $CUDA_VISIBLE_DEVICES"
 ../../../../../envs/meddinov3/bin/python -Bu match_day.py "$tag" "$stage" >"$p/$stage.log" 2>&1
done
echo DONE
