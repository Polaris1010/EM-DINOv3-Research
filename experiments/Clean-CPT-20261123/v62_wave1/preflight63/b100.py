import numpy as np,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[4]/'mitoverse_full_stage1_20260928_163120'
p=root/'data/pretrain_all_mitoverse.json'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='3fd614082bf584c21e212884856875e328104ea09a293a95510c0f5f3117edb9'
assert hashlib.sha256((root/'scripts/ssl_full_data.py').read_bytes()).hexdigest()=='7c347451788969f5b49acc58d53f103cef0d771deb27b4a012443e9f6613b560'
v=json.loads(p.read_text())['volumes']
a=np.zeros(sum(r['shape'][0] for r in v),np.int32)
for i in range(4800000):a[np.random.default_rng(i).integers(len(a))]+=1
offset=0
ex={}
for r in v:
    z=r['shape'][0]
    ex[r['volume_id']]=int(a[offset:offset+z].sum())
    offset+=z
print(json.dumps(dict(counts=ex,unique=int((a>0).sum()))))
