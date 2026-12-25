import numpy as np
from scipy.special import expit
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from critical_v2 import critical
def pick(on,i):
 rng=np.random.default_rng(723+i)
 b,c,d=expit(on);q=np.minimum(np.minimum(b-.5,.3-c),d-.25)
 cs={};inside=np.zeros(q.shape,bool);inside[10:-10,18:-18,18:-18]=True
 def sel(k,m):
  z=np.flatnonzero(inside&m)
  if len(z):cs[k]=np.array(np.unravel_index(rng.choice(z),q.shape))
 sel('R0',True);sel('R1',(b>.5)&(c>.3));sel('R2',abs(q)<.015)
 pts=np.argwhere(inside&(q==nd.maximum_filter(q,(5,9,9)))&(q>0))
 pairs=list(sorted(cKDTree(pts).query_pairs(14)));rng.shuffle(pairs)
 st=np.ones((3,3,3))
 for i,j in pairs[:200]:
  a,t=pts[i],pts[j]
  if np.linalg.norm(a-t)<5:continue
  start=(a+t)//2-9
  x=q[tuple(slice(h,h+19) for h in start)]
  l,r=tuple(a-start),tuple(t-start)
  s=critical(x,l,r);level=x[s]
  if level>0 and 'R4' not in cs:cs['R4']=(a+t)//2
  if s in (l,r) or not inside[tuple(start+s)]:continue
  mask=x>=level;mask[s]=False
  z=nd.label(mask,st)[0]
  if z[l]!=z[r] and 'R3' not in cs:cs['R3']=start+s
  if len(cs)==5:break
 return cs
