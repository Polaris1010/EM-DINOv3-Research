#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$(hostname)" in
 mira-4090-7) cards="1 2 3"; main=C10-v2;;
 *) exit 13;;
esac
root=${1:?}
[[ $root =~ ^rescue20[a-z]*$ ]]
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
 "$py" -m torch.distributed.run --standalone --nproc_per_node=3 rescue_cpt.py >"$RUN63/run.log" 2>&1
 echo "$(date -Is) finished $RUN63"
}
mkdir -p "$root/$main"
launch "$main" smoke
"$py" - "$root/$main/smoke" <<'PY'
import json,pathlib,sys
for f in range(3):
 r=list(map(json.loads,(pathlib.Path(sys.argv[1])/f'steps_rank{f}.jsonl').read_text().splitlines()))
 assert len(r)==200 and any(x['alpha_grad']!=0 for x in r)
 assert all(x['loss_fp32']>0 and x['erank']>1 for x in r)
 print(f,r[-1]['tanh_alpha'],r[-1]['erank'])
PY
launch "$main" formal
