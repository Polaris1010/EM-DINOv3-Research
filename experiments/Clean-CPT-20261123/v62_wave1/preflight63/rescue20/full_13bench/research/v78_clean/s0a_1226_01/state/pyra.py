from pathlib import Path
import numpy as np,json,csv,functools
from concurrent.futures import ThreadPoolExecutor
W=Path(__file__).resolve().parent
D=W/'prepared/Dataset962_BCFull/nnUNetPlans_3d_fullres'
P=np.array([175,275,242])
@functools.lru_cache(26)
def positions(k,force):
 return np.load(W/(k+str(int(force))+'.npy'))
def pick(k,seg,patch,force):
 assert np.array_equal(patch,P)
 ids=positions(k,bool(force))
 origin=np.array(np.unravel_index(int(ids[np.random.randint(len(ids))]),np.array(seg.shape)-P+1))
 center=tuple(origin+P//2)
 assert seg[center]>=16384 and (not force or seg[center]&4096)
 return origin.tolist(),(origin+P).tolist()
def test(k):
 a=np.load(D/(k+'_seg.npy'),mmap_mode='r')[0]
 im=np.load(D/(k+'.npy'),mmap_mode='r')[0]
 assert a.shape==im.shape
 n=np.array(a.shape)-P+1
 core=a[tuple(slice(x//2,x//2+j)for x,j in zip(P,n))]
 valid=a>=16384
 assert not np.any(im[~valid])
 from scipy.ndimage import minimum_filter1d
 full=valid
 if not valid.all():
  for i,h in enumerate(P):
   full=minimum_filter1d(full,h,axis=i)[(slice(None),)*i+(slice(h//2,-((h-1)//2)),)]
  count=int(full.sum())
 else:count=int(n.prod())
 counts=[]
 for force in (0,1):
  ok=core>=16384
  if force:ok &= (core&4096)>0
  candidates=np.flatnonzero(ok).astype('i4')
  assert len(candidates)>0,k
  np.save(W/(k+str(force)+'.npy'),candidates)
  counts.append(len(candidates))
  for i in range(256):
   l,u=pick(k,a,P,force)
   assert min(l)>=0 and np.all(np.array(u)<=a.shape)
   if force:assert np.all((np.array(l)+P//2)<u)
 row=[k,int(n.prod()),count,*counts,256,256];print(row,flush=True);return row
if __name__=='__main__':
 assert (W/'OFFICIAL_READY').is_file()
 cases=sorted(k for k in json.loads((W/'DATA_MANIFEST.json').read_text())['fold']['train'] if 'pyra' in k)
 assert len(cases)==13
 np.random.seed(20261015)
 with ThreadPoolExecutor(4) as pool:rows=list(pool.map(test,cases))
 with (W/'windows.csv').open('w')as f:
  c=csv.writer(f);c.writerow(['case','all','full_valid','valid_center','forced_fg_center','ordinary_checks','forced_checks']);c.writerows(rows)
 print('PASS 13/13')
