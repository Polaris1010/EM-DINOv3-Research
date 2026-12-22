set -eu
until test -s rescue20/FG1_BF26_10k/DONE.json;do sleep 60;done
for k in jiang25_vol2 muller21_high_c1;do
 until [[ $(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits) -lt 500 && -z $(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader) ]];do sleep 60;done
 bash rescue_start.sh 0 int26.py FG1_BF26_10k "$k"
done
