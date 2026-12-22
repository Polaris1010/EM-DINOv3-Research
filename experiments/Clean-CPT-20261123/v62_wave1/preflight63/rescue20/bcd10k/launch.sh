set -euo pipefail
r=rescue20/bcd10k
test "$(hostname)" = mira-4090-5
test -s "$r/label_sanity.log"
test -f "$r/LABELS_READY"
grep -q 'PASS 14/14' "$r/label_sanity.log"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
names=(N0_BCD_10k P0_FG1_BCD_10k N2_FG0_BCD_10k FG1_BCD_10k)
arms=(N0 N1 N2 N2)
for i in 0 1 2 3; do
 test "$(nvidia-smi -i "$i" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500
 test -z "$(nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader)"
 test ! -e "$r/${names[$i]}"
 test ! -e "$r/${names[$i]}.log"
done
for i in 0 1 2 3; do
 n=${names[$i]}
 tmux new-session -d -s "$n" -P -F '#{session_name} #{pane_pid}' "exec bash run27.sh $i $r/train.py ${arms[$i]} $n >$r/$n.log 2>&1"
done
