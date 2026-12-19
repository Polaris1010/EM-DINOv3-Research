#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$(hostname)" in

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

test "$(hostname)" = mira-4090-5
unset CUDA_VISIBLE_DEVICES
launch(){
 export ARM63=$1 PHASE63=$2 RUN63="$root/$1/$2"
 while true;do
  mapfile -t ids < <(nvidia-smi --query-gpu=memory.free,uuid --format=csv,noheader,nounits |sort -nr|awk -F', ' '$1>=14336{print $2}'|head -3)
  if [[ ${#ids[@]} == 3 ]];then break;fi
  sleep 30
 done
 export CLEAN_GPU_UUIDS=$(IFS=,;echo "${ids[*]}")
 export CUDA_VISIBLE_DEVICES=$CLEAN_GPU_UUIDS
 nvidia-smi --query-gpu=index,uuid,memory.free --format=csv
 echo "$(date -Is) $RUN63 $CUDA_VISIBLE_DEVICES"
 mkdir "$RUN63"
 "$py" -m torch.distributed.run --standalone --nproc_per_node=3 aug_share.py >"$RUN63/run.log" 2>&1
 unset CUDA_VISIBLE_DEVICES
}
launch C01-aug smoke
"$py" - "$root" <<'PY'
import sys,pathlib,json,math
p=pathlib.Path(sys.argv[1])
for rank in range(3):
 def rows(arm,mode):
  return [json.loads(x) for x in (p/arm/mode/f'steps_rank{rank}.jsonl').open() if x.strip()][:200]
 a=rows('C01-aug','smoke')
 assert len(a)==200
 for ref in ('C00','C10'):
  b=rows(ref,'formal')
  assert len(b)==200
  for i,(x,y) in enumerate(zip(a,b),1):
   assert x['step']==i and all(x[k]==y[k] for k in ['lr','aug_sha','sample_chain','views_sha'])
   assert x['transformed_sha']!=x['aug_sha']
   assert all(math.isfinite(z) for z in [x['loss_fp32'],x['grad_norm'],x['erank'],*x['parts_fp32'].values()])
   assert x['loss_fp32']>0 and x['grad_norm']>0 and x['erank']>1
   assert x["free_bytes"]>1.5*2**30
 assert len(set(x['loss_fp32'] for x in a))>1
 print(rank,a[-1]['loss_fp32'],a[-1]['sample_chain'])
(p/'C01-aug'/'SMOKE.PASS').touch(exist_ok=False)
PY
launch C01-aug formal
