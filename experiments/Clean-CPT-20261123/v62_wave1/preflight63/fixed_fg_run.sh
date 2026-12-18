#!/bin/bash
set -eu
test "$(hostname)" = mira-4090-8
python3 -B fixed_fg_audit.py
for i in 1 2 3;do
 u=$(nvidia-smi -i "$i" --query-gpu=uuid --format=csv,noheader)
 nvidia-smi -i "$u" --query-gpu=index,memory.used --format=csv
 test "$(nvidia-smi -i "$u" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 400 || continue
 test -z "$(nvidia-smi -i "$u" --query-compute-apps=pid --format=csv,noheader)" || continue
 test ! -e fgqueue$i.log || continue
 tmux new-session -d -s v63_fgq$i "exec bash fg_task.sh $i $u >fgqueue$i.log 2>&1"
 tmux list-panes -t v63_fgq$i -F '#{session_name} #{pane_pid}'
done
