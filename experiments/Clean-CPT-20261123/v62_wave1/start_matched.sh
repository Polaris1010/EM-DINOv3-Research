#!/bin/bash
set -eu
cd "$(dirname "$0")"
test "$(hostname)" = mira-4090-8
nvidia-smi --query-gpu=index,uuid,memory.used --format=csv
ids=(GPU-034103d3-12db-81f4-99c2-d460723b1ddb GPU-e7aaafa4-9c15-efe1-22da-25ecb7dbaffc GPU-19078a56-be0c-a9a5-d145-8654f72b4fa3 GPU-ba122f4c-753f-26cf-cdca-df4009113655)
for i in 0 1 2 3; do
  u=${ids[$i]}
  name=v62_N${i}_$1
  test ! -e "$name.log" && test ! -e "$name" || continue
  test "$(nvidia-smi -i "$u" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 || continue
  test -z "$(nvidia-smi -i "$u" --query-compute-apps=pid --format=csv,noheader)" || continue
  tmux new-session -d -s "$name" "exec env CUDA_VISIBLE_DEVICES=$u PYTHONHASHSEED=20261015 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ../../../../envs/meddinov3/bin/python -Bu $2 N$i $name >$name.log 2>&1"
  tmux list-panes -t "$name" -F '#{session_name} #{pane_pid}'
done
