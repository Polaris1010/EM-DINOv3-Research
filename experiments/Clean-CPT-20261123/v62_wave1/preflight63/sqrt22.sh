#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$(hostname)" in
 mira-4090-7) cards="1 2 3"; main=C00-sqrtN;;
 *) exit 13;;
esac
root=${1:?}
[[ $root =~ ^rescue20$ ]]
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
 if [[ $2 == smoke ]];then export RUN63="${RUN63}_worker";fi
 echo "$(date -Is) waiting $RUN63 $cards"
 until idle;do sleep 45;done
 nvidia-smi -i 1,2,3 --query-gpu=index,uuid,memory.used --format=csv
 mkdir "$RUN63"
 echo "$(date -Is) starting $RUN63"
 "$py" -m torch.distributed.run --standalone --nproc_per_node=3 sqrt22.py >"$RUN63/run.log" 2>&1
 echo "$(date -Is) finished $RUN63"
}
test ! -e "$root/$main/formal"
launch "$main" smoke
"$py" - "$root/$main/smoke_worker" <<'PY'
import json,csv,math,pathlib,sys,collections
p=pathlib.Path(sys.argv[1]);c=collections.Counter()
for i in range(3):
 rows=list(map(json.loads,(p/f'steps_rank{i}.jsonl').read_text().splitlines()))
 assert len(rows)==200
 for x in rows:
    assert math.isfinite(x['loss_fp32']) and x['loss_fp32']>0 and x['erank']>5
    c.update(x['sources'])
w={x['source']:int(x['clean_slices'])**.5 for x in csv.DictReader(open('sources.csv')) if int(x['clean_slices'])}
n=sum(c.values());print(n,c)
assert 4500<n<5100 and set(w)==set(c)
for k,v in w.items():
 e=n*v/sum(w.values())
 assert abs(c[k]-e)<6*e**.5
(p/'sampling_pass.json').write_text(json.dumps(c))
PY
launch "$main" formal
until test -s rescue20/sqrt_after.sh;do sleep 30;done
bash rescue20/sqrt_after.sh
