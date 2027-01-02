set -eu
cd "$(dirname "$0")"/..
export PYTHONPATH="$PWD/source" TMPDIR="$PWD/scratch" XDG_CACHE_HOME="$PWD/scratch" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
unset EM_STAGE2_RMS_CAP
C=PROJECT_ROOT
i="$1"
shift
for m in "$@";do
 case "$m" in
 MitoNet-FT) p="$C/mv4_official_mitonet_20261014/venv/bin/python";;
 uSAM2-*) p="$C/frontier_baselines_20261202/envs/microsam2/bin/python";;
 *) p=PROJECT_HOME/envs/meddinov3/bin/python;;
 esac
 test ! -f logs/replay_$m || continue
 "$p" -Bu source/temretry.py "$i" "$m" >logs/replay_$m 2>&1 || echo "check $m"
done