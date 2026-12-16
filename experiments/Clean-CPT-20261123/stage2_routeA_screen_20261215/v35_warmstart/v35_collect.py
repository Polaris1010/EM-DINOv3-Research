"""Summarize the paired runs once all final receipts are present."""
import csv,ctypes,json,os
from pathlib import Path
root=Path(__file__).resolve().parent
arms=('W0_contextfix','W1_contextfix')
volumes=('jiang25_vol2','muller21_high_c1')
files=[root/a/f'final{k}.json' for a in arms for k in volumes]
native=root/arms[1]/'F3_ORACLE_DECOMPOSITION.csv'
lib=ctypes.CDLL(None)
fd=lib.inotify_init()
assert fd>=0
for arm in arms:
    assert lib.inotify_add_watch(fd,os.fsencode(root/arm),8|128)>=0
while True:
    if all(f.exists() for f in files) and native.exists():
        with native.open() as f:r=list(csv.DictReader(f))
        if len(r)==16:break
    os.read(fd,65536)
with (root/'WARMSTART_COMPARISON.csv').open('x',newline='') as f:
    rows=[]
    for arm in arms:
        for k in volumes:
            row=json.loads((root/arm/f'final{k}.json').read_text())
            rows.append(dict(arm=arm,volume=k,decode='PP3',min_voxels='',**row))
    for row in r:
        if row['quadrant']=='O3':
            rows.append(dict(arm=arms[1],decode='F3',**row))
    w=csv.DictWriter(f,list(dict.fromkeys(key for row in rows for key in row)))
    w.writeheader();w.writerows(rows)
print('COMPARISON_READY',flush=True)
