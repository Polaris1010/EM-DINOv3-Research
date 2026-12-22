"""Prime file pages from existing train-only arrays, no pinned buffers or copies."""
from pathlib import Path
import os,json,time
assert os.uname().nodename=='mira-4090-4'
r=Path(__file__).resolve().parent
d=next((r/'prepared').glob('*/nnUNetPlans_3d_fullres'))
s=json.loads((d.parent/'splits_final.json').read_text())[0]
assert len(s['train'])==12 and not set(s['train']).intersection(s['val'])
buf=bytearray(4*1024**2)
for k in s['train']:
    for ext in ('.npy','_seg.npy'):
        with (d/(k+ext)).open('rb',buffering=0) as f:
            while True:
                avail=int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable')).split()[1])
                if avail<220*1024**2:raise SystemExit('host memory guard')
                start=time.monotonic()
                if not f.readinto(buf):break
                time.sleep(max(0,1/16-(time.monotonic()-start)))
        print(k,ext,f.name.name if hasattr(f.name,'name') else 'cached',flush=True)
print('DONE')
