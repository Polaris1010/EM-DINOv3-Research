set -eu
test "$(hostname)" = mira-4090-8
e=rescue20/extra23
key=me2-pyra_test01
exec 9>"$e/recovery24.lock"
flock -n 9 || exit 1
for model in N0 N2 FG1_C00_30k FG1_C01-aug_30k FG1_CleanC0_100k_2k FG1_CleanC0_100k_10k_at2k FG1_sqrtN_30k;do
 d=$e/volumes/${model}_$key
 [[ ! -e $d/done.json ]] || continue
 if [[ $model == FG1_sqrtN_30k ]];then
  until test -f rescue20/$model/DONE.json;do sleep 180;done
 fi
 mkdir -p "$d" "rescue20/external22/${model}_$key"
 until [[ $(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits) -lt 500 && -z $(nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader) && $(awk '/MemAvailable/{print $2}' /proc/meminfo) -gt 350000000 ]];do sleep 60;done
 (
 flock 8
 if [[ -e $d/done.json ]];then exit 0;fi
 echo "$(date) $model START"
 bash rescue_start.sh 3 pyra24.py "$model" "$key" >>"$d/recovery24.log" 2>&1
 echo "$(date) $model DONE"
 ) 8>rescue20/external22/${model}_$key/lock
done
