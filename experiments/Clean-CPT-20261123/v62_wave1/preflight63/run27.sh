set -eu
g=$1; shift
case $(hostname):$g in mira-4090-[45]:[0123]|mira-4090-9:[012]) ;; *) exit 1;; esac
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader)
test -n "$CUDA_VISIBLE_DEVICES"
test "$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500
test -z "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)"
export GPU_INDEX=$g OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=20261015 PYTHONDONTWRITEBYTECODE=1
exec ../../../../../envs/meddinov3/bin/python -Bu "$@"
