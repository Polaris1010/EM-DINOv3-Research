#!/bin/bash
set -eu
cd "$(dirname "$0")"
py="$PWD/../../../../envs/meddinov3/bin/python"
mode=$1
tag=$2
shift 2
for model in P0 Clean-C0_100k Clean-C1_100k; do
  uuid=$1
  shift
  used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)
  jobs=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
  [ "$used" -lt 500 ] && [ -z "$jobs" ] || { echo "occupied $uuid"; continue; }
  name=v62_${mode}_${model}_${tag}
  test ! -e "$name.log" && test ! -e "$name" || exit 1
  tmux new-session -d -s "$name" "exec env CUDA_VISIBLE_DEVICES=$uuid OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $py -Bu additional.py $model $mode $name >$name.log 2>&1"
  tmux list-panes -t "$name" -F '#{session_name} #{pane_pid}'
done
