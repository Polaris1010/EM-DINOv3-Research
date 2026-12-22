set -eu
run=FG1_CleanC0_100k_$2
bash rescue_start.sh "$1" fg21.py N2 "$run"
until test -f rescue20/pp21.ready;do sleep 30;done
for k in jiang25_vol2 muller21_high_c1;do
 bash rescue_start.sh "$1" replay21.py "$run" "$k"
done
