#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$(hostname)" in
 mira-4090-8) cards="1 2 3"; main=C00;;
 mira-4090-5) cards="0 1 2"; main=C10;;
 *) exit 13;;
esac
root=${1:?}
[[ $root =~ ^w2_[a-z0-9]+$ ]]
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
 nvidia-smi --query-gpu=index,uuid,memory.used --format=csv
 mkdir "$RUN63"
 echo "$(date -Is) starting $RUN63"
 "$py" -m torch.distributed.run --standalone --nproc_per_node=3 wave2_det.py >"$RUN63/run.log" 2>&1
 echo "$(date -Is) finished $RUN63"
}
if [[ $main == C00 ]];then
 trap 'touch "$root/FAILED"' ERR
 for a in C00 C10;do launch "$a" fresh; launch "$a" restart;done
 "$py" - "$root" <<'PY'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1])
for mode in ['fresh','restart']:
 for i in range(3):
  a,b=[json.loads((p/k/mode/f'result_rank{i}.json').read_text()) for k in ('C00','C10')]
  assert all(a[k]==b[k] for k in ('sample_chain','aug_sha','views_sha','lr'))
  for r in (a,b):
   assert r['gpu_total_bytes']-r['gpu_peak_used_bytes']>=1.5*2**30
   assert r['step']==2 and r['loss_fp32']>0
   if mode=='restart' and i==0: assert max(r['student_max_abs'],r['teacher_max_abs'])<=1e-6
PY
 sha256sum wave2_det.py cpt_b.py w2_det.sh >"$root/gates.tmp"
 mv -n "$root/gates.tmp" "$root/GATES.READY"
else
 until [[ -s $root/GATES.READY ]];do test ! -e "$root/FAILED" || exit 1; sleep 20;done
fi
sha256sum -c "$root/GATES.READY"
launch "$main" formal
