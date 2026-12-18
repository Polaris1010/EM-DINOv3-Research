#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
py=../../../../envs/meddinov3/bin/python
"$py" -B check_matched.py a >/dev/null
case $(hostname) in
 mira-4090-8) key=jiang25_vol2 ;;
 mira-4090-5) key=muller21_high_c1 ;;
 *) exit 2 ;;
esac
nvidia-smi --query-gpu=index,uuid,memory.used --format=csv
test "$(awk '/MemAvailable/ {print $2}' /proc/meminfo)" -gt 180000000
for i in 0 1 2 3; do
  u=$(nvidia-smi -i "$i" --query-gpu=uuid --format=csv,noheader)
  name=v62_pair_N${i}_$key
  test ! -e "$name.log" && test ! -e "$name" || continue
  test "$(nvidia-smi -i "$u" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 || continue
  test -z "$(nvidia-smi -i "$u" --query-compute-apps=pid --format=csv,noheader)" || continue
  tmux new-session -d -s "$name" "exec env CUDA_VISIBLE_DEVICES=$u OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $py -Bu paired_volume.py $key $name v62_N${i}_a >$name.log 2>&1"
  tmux list-panes -t "$name" -F '#{session_name} #{pane_pid}'
done
