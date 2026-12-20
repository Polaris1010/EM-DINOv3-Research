#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$(hostname)" in
 mira-4090-8) cards="1 2 3"; main=C01;;
 mira-4090-7) cards="1 2 3"; main=C11;;
 *) exit 13;;
esac
root=${1:?}
[[ $root =~ ^w3_[a-z0-9]+$ ]]
project=$(realpath ../../../../..)
py="$project/dinov3_shared/bin/python"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$project/codex/mitotopo_20260908_round2/deps:$project/DINOv3/dinov3"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${cards// /,}
idle(){
 ids=()
 for i in $cards;do
  used=$(nvidia-smi -i "$i" --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
  pids=$(nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader) || return 1
  [[ "$used" -lt 400 && -z "$pids" ]] || return 1
  ids+=("$(nvidia-smi -i "$i" --query-gpu=uuid --format=csv,noheader)") || return 1
 done
 export CLEAN_GPU_UUIDS=$(IFS=,; echo "${ids[*]}")
}
launch(){
 export ARM63=$1 PHASE63=$2 RUN63="$root/$1/$2"
 echo "$(date -Is) waiting $RUN63 $cards"
 until idle;do sleep 45;done
 nvidia-smi -i 1,2,3 --query-gpu=index,uuid,memory.used --format=csv
 mkdir "$RUN63"
 echo "$(date -Is) starting $RUN63"
 "$py" -m torch.distributed.run --standalone --nproc_per_node=3 w3_formal.py >"$RUN63/run.log" 2>&1
 echo "$(date -Is) finished $RUN63"
}

test -s "w2_b/$main/smoke/result_rank2.json"
mkdir -p "$root/$main"
launch "$main" formal
