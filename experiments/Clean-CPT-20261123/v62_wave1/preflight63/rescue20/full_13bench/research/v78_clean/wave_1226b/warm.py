import os,json,time,hashlib,random
from pathlib import Path
r=Path(os.environ['r']);d=r/'prepared/Dataset962_BCFull/nnUNetPlans_3d_fullres'
keys=json.load(open(r/'DATA_MANIFEST.json'))['fold']['train']
assert len(keys)==27 and all('_train' in k for k in keys)
files=sorted((d/(k+s) for k in keys for s in ('.npy','_seg.npy')),key=lambda x:x.stat().st_size)
if os.uname().nodename.endswith('9'): files=files[::2]+files[1::2]
start=time.monotonic();size=0
for f in files:
 with f.open('rb') as fp:
  while True:
   if int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])<220*1024**2:raise SystemExit('low memory')
   data=fp.read(4*1024**2)
   if not data:break
   size+=len(data)
   delay=size/(96*1024**2)-(time.monotonic()-start)
   if delay>0:time.sleep(delay)
 print(f.name,round(size/2**30,3),round(time.monotonic()-start,1),flush=True)
print('COMPLETE')
