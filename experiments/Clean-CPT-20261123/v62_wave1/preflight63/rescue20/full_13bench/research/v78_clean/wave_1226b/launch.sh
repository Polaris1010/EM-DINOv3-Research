set -euo pipefail
i=$1; job=$2
case $(hostname) in
mira-4090-4) ids=(bf09d6dc f28d7a27 810e46d6 71725d2c);;
mira-4090-9) ids=(18abc488 86947634 67d30e25 af3a8aaa);;
*) exit 1;;esac
query(){ nvidia-smi -i "$i" --query-gpu="$1" --format=csv,noheader,nounits; }
uid=$(query uuid)
[[ "$uid" == GPU-${ids[$i]}-* ]]
exec 9<"$r/../$uid.lck";flock -n 9
exec 8>"$w/locks/$uid";flock -n 8
[[ $(query memory.used) -lt 500 && -z "$(nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader)" ]]
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -gt 150000000
test "$(df -Pk "$w"|awk 'END{print $4}')" -gt 3000000000
export GPU_INDEX=$i CUDA_VISIBLE_DEVICES=$uid PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
echo "$(date -u) $(hostname) $uid $$ $job"
case "$job" in A) exec "$p" -Bu "$w/phase.py";;val) exec "$p" -Bu "$w/validate.py";;*) exec "$p" -Bu "$w/run.py" "$job";;esac
