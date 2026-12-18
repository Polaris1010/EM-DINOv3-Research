#!/bin/bash
set -eu
nvidia-smi --query-gpu=index,uuid,memory.used --format=csv
nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv
case $(hostname) in
 mira-4090-8) cards="0";;
 mira-4090-7) cards="1 2 3";;
 *) exit 1;;
esac
python3 -B fixed_fg_audit.py >/dev/null
test "$(grep -c '^PASS' ds_b.log)" -eq 5
test "$(ls map*/DECODED | wc -l)" -eq 13
for i in $cards; do
 u=$(nvidia-smi -i "$i" --query-gpu=uuid --format=csv,noheader)
 name=v63_N${i}_2k
 test ! -e "$name" && test ! -e "$name.log" || continue
 test "$(nvidia-smi -i "$u" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 400 || continue
 test -z "$(nvidia-smi -i "$u" --query-compute-apps=pid --format=csv,noheader)" || continue
 tmux new-session -d -s "$name" "exec env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=20261015 CUDA_VISIBLE_DEVICES=$u ../../../../../envs/meddinov3/bin/python -Bu paired2k.py N$i $name >$name.log 2>&1"
 tmux list-panes -t "$name" -F '#{session_name} #{pane_pid}'
done
