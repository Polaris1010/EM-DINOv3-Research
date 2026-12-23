import numpy as np
from scipy import ndimage as ndi
from collections import Counter
def details(y,z,seeds,ok,s,links,old,sp):
 a=Counter();contacts=Counter()
 for i in range(0,len(y),12):
  sl=slice(i,i+12)
  ids,n=np.unique(y[sl][(seeds[sl]>0)&ok[sl]],return_counts=True)
  a.update(dict(zip(ids,n)))
  for ax in range(3):
   t=y[i:i+12+(ax==0)]
   u,v=np.moveaxis(t,ax,0)[:-1],np.moveaxis(t,ax,0)[1:]
   mask=(u!=v)&(u>0)&(v>0)
   for f in (u,v):
    keys,c=np.unique(f[mask],return_counts=True)
    contacts.update(dict(zip(keys,c)))
 def stats(label,vol,axis):
  boxes=ndi.find_objects(label)
  rows=[]
  for k,size in vol.items():
   lengths=[j.stop-j.start for j in boxes[int(k)-1]]
   lengths_nm=np.array(lengths)*sp
   n=sum(v for pair,v in s.overlaps.items() if pair[axis]==k)
   best=max([v/(s.gt[g]+s.pred[p]-v) for (g,p),v in s.overlaps.items() if (g,p)[axis]==k]+[0.])
   rows.append([k,size,n/size,best,lengths[0],max(lengths_nm)/min(lengths_nm),contacts[k] if not axis else None,a[k] if not axis else None,k in (links.values() if axis else links)])
  return rows
 return dict(no_seed=sum(a[k]==0 for k in s.gt),lost_match=len(old[3].keys()-links.keys()),removed=len(old[1].pred)-len(s.pred),columns='id voxels overlap bestIoU Z bbox_elongation contact_faces seed_vox matched',GT=stats(y,s.gt,0),P=stats(z,s.pred,1),edges=[[g,p,n] for (g,p),n in s.overlaps.items()])

