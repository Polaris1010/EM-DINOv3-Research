set -eu
g=$1
test "$(hostname)" = mira-4090-8
[[ "$g" == 0 || "$g" == 2 ]]
e=rescue20/extra23
for m in C00_30000_joint C10_30000_joint C10_30000_cem C11_30000_cem C10-v2_10000_cem;do
 (
 flock -n 9 || exit 0
 test ! -e "$e/pyra2/$m/summary.csv" || exit 0
 test ! -e "$e/$m.err" || exit 0
 test "$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 14800 || exit 0
 for pid in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader);do
   tr '\0' '\n' <"/proc/$pid/cmdline" |grep -Ex 'external23.py|post23b.py|replay21.py|mid23.py' >/dev/null || exit 0
 done
 echo "$(date) $m"
 bash rescue_start.sh "$g" py23.py "${m%_*}" "${m##*_}" >>"$e/$m.log" 2>&1 || touch "$e/$m.err"
 ) 9>"$e/$m.lock"
done
