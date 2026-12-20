#!/bin/bash
set -euo pipefail
export GPU_INDEX=$1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=20261015 PYTHONDONTWRITEBYTECODE=1
case "$(hostname):$1" in mira-4090-8:[0123]|mira-4090-7:[123]|mira-4090-5:[0123]) ;; *) exit 1;;esac
nvidia-smi -i "$1" --query-gpu=index,uuid,memory.free --format=csv
test "$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 14500
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)
shift
exec ../../../../../envs/meddinov3/bin/python -Bu "$@"
