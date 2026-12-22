set -eu
unset CLEAN_GPU_UUIDS PYTHONPATH
export BC_ARM=C00-sqrtN
idle21(){ until test "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500;do sleep 30;done; }
(
 idle21 2
 bash rescue_start.sh 2 fgsqrt21.py N2 FG1_sqrtN_30k
 for k in jiang25_vol2 muller21_high_c1;do bash rescue_start.sh 2 replay21.py FG1_sqrtN_30k "$k";done
) >rescue20/sqrt_fg.log 2>&1 &
pid=$!
idle21 1
for m in smoke formal;do bash rescue_start.sh 1 matchsqrt21.py C00-sqrtN_30000 "$m";done
bash rescue_start.sh 1 benchsqrt21.py C00-sqrtN_30000 cem
wait "$pid"
../../../../../envs/meddinov3/bin/python -B compare21.py
