set -eu
cd "$(dirname "$0")"
g=$1
case "$(hostname):$g" in mira-4090-5:[0123]|mira-4090-8:[0123]);;*)exit 9;;esac
r=rescue20
e=$r/extra23
idle(){
 test "$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 && test -z "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)"
}
if [[ $2 == aug ]];then
 for k in jiang25_vol2 muller21_high_c1;do
  until idle;do sleep 40;done
  bash rescue_start.sh "$g" post23b.py FG1_C01-aug_30k "$k"
 done
fi
while :;do
 until idle;do sleep 40;done
 for a in C01-aug_30000_cem C00_30000_joint C10_30000_joint C10_30000_cem C10-v2_10000_cem C11_30000_cem C00_30000_cem C00-sqrtN_30000_cem;do
  [[ -s $r/bench/$a/complete.json && ! -f $e/pyra2/$a/summary.csv && ! -e $e/$a.err ]] || continue
  if [[ $a == C00_30000_cem ]] && tmux has-session -t =py23a 2>/dev/null;then continue;fi
  (
   flock -n 9 || exit 0
   [[ ! -e $e/pyra2/$a/summary.csv ]] || exit 0
   idle || exit 0
   echo "$(date) $a"
   bash rescue_start.sh "$g" py23.py "${a%_*}" "${a##*_}" >>"$e/$a.log" 2>&1 || touch "$e/$a.err"
  ) 9>"$e/$a.lock"
 done
 [[ $(find "$e/pyra2" -name summary.csv |wc -l) -lt 8 ]] || exit 0
 if [[ $2 == aug || $2 == quick ]] && [[ $(find "$e/pyra2" -name summary.csv|wc -l) -ge 7 ]];then exit 0;fi
 sleep 55
done
