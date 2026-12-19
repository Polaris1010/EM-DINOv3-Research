#!/bin/bash
set -eu
test "$(hostname)" = mira-4090-8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py=../../../../../envs/meddinov3/bin/python
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
for a in N0 N1 N2 N3;do
 for key in jiang25_vol2 muller21_high_c1;do
  path=night98/${a}_$key
  test ! -s "$path/READY" || continue
  test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 400
  test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
  "$py" -Bu volume2k.py "$key" "$path" "v63_${a}_2k" on >"$path.log" 2>&1
 done
done
"$py" - <<'PY'
import csv,json,pathlib
root=pathlib.Path('night98')
rows=[dict(name=d.name,seconds=float((d/'READY').read_text()),**json.loads((d/'scores.json').read_text())) for d in sorted(root.glob('N?_*')) if d.is_dir()]
assert len(rows)==8
with (root/'matched2k.csv').open('x') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
PY
