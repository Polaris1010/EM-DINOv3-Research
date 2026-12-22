"""Read-only page cache priming for aligned crops, no dataset writes or pinning."""
import time,json,glob,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent
base=next((root/'prepared').glob('*/nnUNetPlans_3d_fullres'))
order=[]
for l in open(root.parent/'N0cos29_10k/trace.jsonl'):
    for k in json.loads(l)['source']:
        if k not in order:order.append(k)
    if len(order)==12:break
assert set(order)==set(json.load(open(base.parent/'splits_final.json'))[0]['train'])
def prime(k):
    b=bytearray(4194304)
    for ext in ['.npy','_seg.npy']:
        with open(base/(k+ext),'rb',buffering=0) as f:
            while f.readinto(b):
                if int(next(x for x in open('/proc/meminfo') if x.startswith('MemAvailable')).split()[1]) < 150*1024**2:
                    raise RuntimeError('Host busy')
        print(k,ext,time.time(),flush=True)
with ThreadPoolExecutor(2) as pool:list(pool.map(prime,order))
print('OK')
