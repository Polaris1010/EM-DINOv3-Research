set -eu
echo WAIT N1 replay
until test -s rescue20/pq_replay/N1_jiang25_vol2.json;do sleep 30;done
for a in FG1_C00_30k N0 N2;do
 for k in jiang25_vol2 muller21_high_c1;do
  until test "$(nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500;do sleep 30;done
  bash rescue_start.sh 2 replay21.py "$a" "$k"
 done
done
