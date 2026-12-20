set -eu
for i in 0 2 3 1; do
for k in jiang25_vol2 muller21_high_c1;do
 bash rescue_start.sh 3 history20.py "$k" "rescue20/N${i}_$k" "v63_N${i}_2k" on
done
done
