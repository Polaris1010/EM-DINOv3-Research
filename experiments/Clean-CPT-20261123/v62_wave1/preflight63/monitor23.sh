set -eu
e=rescue20/extra23
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while true;do
 if ../../../../../envs/meddinov3/bin/python -Bu physical23c.py;then
   if [[ $(find "$e/volumes" -name done.json|wc -l) -eq 136 && $(find "$e/pyra2" -name summary.csv |wc -l) -eq 8 && -s "$e/physical_lock.json" && -s rescue20/sqrt_decision.md && -f rescue20/post21/FG1_CleanC0_100k_10k_at2k_muller21_high_c1/COMPLETE ]];then
    date -Is >"$e/EVAL_READY"
    break
   fi
 fi
 sleep 180
done
