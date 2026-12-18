#!/bin/bash
set -eu
nvidia-smi --query-gpu=index,memory.used --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv
case $(hostname) in
 mira-4090-8) tasks=(N2:muller21_high_c1:orig N0:jiang25_vol2:orig N2:jiang25_vol2:orig);;
 mira-4090-7) tasks=(N1:muller21_high_c1:orig N3:muller21_high_c1:orig N1:jiang25_vol2:orig);;
 *) exit 2;;
esac
for i in 1 2 3;do
 u=$(nvidia-smi -i $i --query-gpu=uuid --format=csv,noheader)
 name=v63_cache_$(hostname)_$i
 test "$(nvidia-smi -i "$u" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 400 || continue
 test -z "$(nvidia-smi -i "$u" --query-compute-apps=pid --format=csv,noheader)" || continue
 test ! -e "$name.log" || continue
 tmux new-session -d -s "$name" "bash cache.sh $u ${tasks[$i-1]} >$name.log 2>&1"
 tmux list-panes -t "$name" -F '#{session_name} #{pane_pid}'
done
