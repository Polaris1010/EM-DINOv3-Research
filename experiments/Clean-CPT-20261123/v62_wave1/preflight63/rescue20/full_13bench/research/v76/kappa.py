from pathlib import Path
import numpy as np,csv,json,itertools
from scipy import ndimage as ndi
from scipy.special import expit
A=Path(__file__).parent
t=json.loads(Path('rescue20/bcd10k/bcd_internal_lock.json').read_text())['thresholds']
def value(x):
 b,c,d=expit(x)
 return np.minimum.reduce([b-t[0],t[1]-c,d-t[2]])
def measure(q,a,b):
 st=np.ones((3,3,3))
 def connected(x):
  if x[a]<=0 or x[b]<=0:return False
  return bool(x[a]==x[b])
 s,n=ndi.label(q>0,st)
 levels=np.unique(q)
 l=0;r=len(levels)
 while l+1<r:
  m=(l+r)//2
  if connected(ndi.label(q>=levels[m],st)[0]):l=m
  else:r=m
 assert (levels[l]>0)==connected(s)
 return float(levels[l]),n,int(connected(s))
def pair(g,ids):
 for j in ids[:3]:
  a=np.argwhere(g==j)
  if len(a)<4:continue
  x=a[np.argmin(((a-a.mean(0))**2).sum(1))]
  y=a[np.argsort(((a-x)**2).sum(1))[len(a)//2]]
  yield int(j),int(j),tuple(x),tuple(y)
 for j,k in itertools.combinations(ids[:3],2):
  a=np.unravel_index(ndi.distance_transform_edt(np.pad(g==j,1))[1:-1,1:-1,1:-1].argmax(),g.shape)
  b=np.unravel_index(ndi.distance_transform_edt(np.pad(g==k,1))[1:-1,1:-1,1:-1].argmax(),g.shape)
  yield int(j),int(k),a,b
with (A/'kappa_pilot.csv').open('x') as f:
 w=csv.writer(f);w.writerow('source window step kind center gt1 gt2 censored dPQ dkappa dseeds dbridge dfragment on off'.split())
 for ef in sorted((A/'hidden_score').glob('*.json')):
  name,idx,step=ef.stem.rsplit('-',2)
  rec=json.loads(ef.read_text())
  if not rec:continue
  data=np.load(A/'wide'/(ef.stem+'.npz'));h=np.load(A/'hidden'/(ef.stem+'.npz'))
  gt=data['gt'];on=data['on'];off=h['off'];starts=data['starts']
  for row in rec:
   center=np.asarray(row['center'])
   j=list(h['keys']).index(row['kind'])
   region=tuple(slice(max(0,i-l),i+l+1) for i,l in zip(center,[7,16,16]))
   g=gt[region];ids,num=np.unique(g[g>0],return_counts=True)
   qs=[value(x[(slice(None),)+region]) for x in (on,off[j])]
   for u,v,a,b in pair(g,ids[np.argsort(-num)]):
    (x,n,c),(y,m,d)=[measure(q,a,b) for q in qs]
    w.writerow([name,idx,step,row['kind'],str((center+starts).tolist()),u,v,row['censored'],row['delta']['PQ3D'],x-y,n-m,(c-d)*int(u!=v),(d-c)*int(u==v),x,y])
  f.flush();print(ef.stem,flush=True)

