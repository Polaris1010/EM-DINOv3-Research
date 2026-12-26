import os,time,json,threading
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1]
assert base.name=='v78_ext_1226d' and base.parent.name=='benchmark'
jobs={'mira-4090-7':['R11_FG1_10k','P0_FG1_10k'],'mira-4090-9':['N0_10k','C9_FG1_10k']}[os.uname().nodename]
def reclaim(j):
 d=base/'val'/(j+'_me2-pyra_test01')
 if not (d/'READY').is_file():return False
 assert json.loads((d/'READY').read_text())['model']==j
 for i in range(3):
  a=np.load(d/f'{i}.npy',mmap_mode='r')
  assert a.shape==(500,4096,4096) and a.dtype==np.float32
  assert all(np.isfinite(a[z]).all() for z in (0,250,499))
  del a
 s=d/'spill'
 assert s.resolve()==s and s.is_dir()
 paths=[s/(n+'.bin') for n in ('blend','full','edge','dist')]
 if any(not p.is_file() for p in paths):return False
 for proc in Path('/proc').iterdir():
  if not proc.name.isdecimal():continue
  try:
   if str(s) in (proc/'maps').read_text(errors='replace'):return False
   for fd in (proc/'fd').iterdir():
    try:
     if os.readlink(fd).startswith(str(s)+'/'):return False
    except FileNotFoundError:pass
  except (FileNotFoundError,ProcessLookupError):continue
 sizes=[91362712056]+[33554432000]*3
 assert all(not p.is_symlink() and p.stat().st_nlink==1 and p.stat().st_size==sz for p,sz in zip(paths,sizes))
 for p in paths:p.unlink()
 print(time.ctime(),j,'spill only',sum(sizes),'bytes',all(not p.exists() for p in paths))
 return True
for _ in range(480):
 jobs=[j for j in jobs if not reclaim(j)]
 if not jobs:break
 threading.Event().wait(90)
