#!/bin/bash
set -eu
export BC_ARM=$2
run=FG1_${2}_30k
bash rescue_start.sh "$1" bc_train20.py N2 "$run"
for k in jiang25_vol2 muller21_high_c1;do
 bash rescue_start.sh "$1" bc_score20.py "$k" "rescue20/$run/$k" "rescue20/$run" on
done
