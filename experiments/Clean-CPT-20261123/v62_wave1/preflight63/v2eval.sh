set -eu
[[ $(hostname) == mira-4090-7 ]]
p=rescue20/C10-v2/formal/checkpoints/step000010000
until [[ -s $p/COMPLETE.json ]];do
 tmux has-session -t =v2rescue || { test -s "$p/COMPLETE.json" || exit 12; }
 sleep 60
done
until [[ $(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits) -lt 500 ]];do sleep 60;done
for mode in smoke formal eval;do
 bash rescue_start.sh 1 v2match.py C10-v2_10000 "$mode"
done
