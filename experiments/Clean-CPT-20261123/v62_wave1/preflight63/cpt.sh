#!/bin/bash
set -eu
cd "$(dirname "$0")"
export ARM63=$1 RUN63=$1_$2 CUDA_VISIBLE_DEVICES=1,2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID
project=$(realpath ../../../../..)
export PYTHONPATH="$project/codex/mitotopo_20260908_round2/deps:$project/DINOv3/dinov3"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
nvidia-smi --query-gpu=index,uuid,memory.used --format=csv
ids=()
for i in 1 2 3; do
 test "$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 300
 test -z "$(nvidia-smi -i $i --query-compute-apps=pid --format=csv,noheader)"
 ids+=("$(nvidia-smi -i $i --query-gpu=uuid --format=csv,noheader)")
done
export CLEAN_GPU_UUIDS=$(IFS=,;echo "${ids[*]}")
mkdir "$RUN63"
tmux new-session -d -s "v63_$RUN63" "exec env CUDA_VISIBLE_DEVICES=1,2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID CLEAN_GPU_UUIDS=$CLEAN_GPU_UUIDS RUN63=$RUN63 ARM63=$ARM63 PYTHONPATH=$PYTHONPATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 $project/dinov3_shared/bin/python -m torch.distributed.run --standalone --nproc_per_node=3 $3 >$RUN63/run.log 2>&1"
tmux list-panes -t "v63_$RUN63" -F '#{session_name} #{pane_pid}'
