from core import *
import numpy as np
from skimage.segmentation import find_boundaries
def describe(m):
 a=[];c=[]
 for j in range(3):
  s=m.sum(axis=tuple(i for i in range(3) if i!=j))
  if not s.sum():return dict(shape=m.shape,n=0)
  a.append([int(np.flatnonzero(s)[0]),int(np.flatnonzero(s)[-1])]);c.append(float(s@np.arange(len(s))/s.sum()))
 return dict(shape=m.shape,n=int(s.sum()),bbox_zyx=a,centroid_zyx=c)
def test48(g,p):
 # Rigid lattice transforms, same voxel size. For unequal axes use nearest integer centre shift, union in infinite canvas.
 rows=[];S=p.shape;u=int(g.sum()+p.sum())
 for perm in itertools.permutations(range(3)):
  R=tuple(S[i] for i in perm);offset=tuple((i-j)//2 for i,j in zip(S,R))
  for flips in itertools.product((0,1),repeat=3):
   r=p.transpose(perm)[tuple(slice(None,None,1-2*i) for i in flips)]
   a=tuple(slice(max(0,x),min(i,x+j)) for i,j,x in zip(S,R,offset))
   b=tuple(slice(max(0,-x),min(j,i-x)) for i,j,x in zip(S,R,offset))
   q=g[a];v=r[b];assert q.shape==v.shape
   t=sum(np.count_nonzero(q[l:l+32]&v[l:l+32]) for l in range(0,len(q),32))
   rows.append(dict(perm=perm,flip=flips,offset=offset,intersection=t,IoU=t/(u-t),same_shape=S==R))
 return rows
def analyze(k,mode,y,mask,pr,v,z):
 g=y>0;p=pr>0
 if mask is not None:g &=mask;p &=mask
 a=np.load(X/'tmp'/v['inputs']['filename'],mmap_mode='r')
 r=dict(metrics=z,gt=describe(g),pred=describe(p),zero_pred=int(np.sum(a[p]==0)),zero_gt=int(np.sum(a[g]==0)),probs={})
 for ax,rec in v['probs'].items():
  f=X/'pred'/mode/rec['path'];assert sha(f)==rec['sha']
  h=np.load(f,mmap_mode='r');j=rec['axis_index'];m=np.moveaxis(g,j,0)
  assert h.shape==m.shape
  s=0.;n=0;b=0;mx=0
  for l in range(0,len(h),32):
   t=h[l:l+32];assert np.isfinite(t).all() and t.min()>=0 and t.max()<=1
   q=t[m[l:l+32]];s+=float(q.sum(dtype=np.float64));n+=int((q>.5).sum());b+=int((t>.5).sum());mx=max(mx,float(q.max(initial=0)))
  r['probs'][ax]=dict(gt_mean=s/r['gt']['n'],gt_max=mx,total_above50=b,gt_above50=n)
 if mode=='BETA':
  rows=test48(g,p)
  assert abs(rows[0]['IoU']-z['IoU'])<1e-12 and len(rows)==48
  r.update(transforms=rows,best=max(rows,key=lambda d:d['IoU']),best_exact=max((q for q in rows if q['same_shape']),key=lambda d:d['IoU']))
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  out=X/'beta_overlays';out.mkdir(exist_ok=True)
  r['images']=[]
  for i in np.argsort(-g.sum((1,2)),kind='stable')[:3]:
   f,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained')
   for ax,obj,col,title in zip(axes,[None,y[i],pr[i]],['','lime','red'],['Raw','GT','MitoNet ZS']):
    ax.imshow(a[i],cmap='gray',vmin=0,vmax=255,interpolation='nearest');ax.axis('off')
    if obj is not None:
     b=find_boundaries(obj,mode='inner')
     ax.contour(b,levels=[.5],colors=[col],linewidths=.5) if b.any() else None
     title+=f'  ({int((obj>0).sum())} pixels)'
    ax.set_title(title)
   f.suptitle(k+'  z='+str(i))
   dest=out/(k+'_z'+str(i)+'.png');f.savefig(dest,dpi=180);plt.close(f)
   r['images'].append(dict(path=dest.name,z=int(i),gt=int(g[i].sum()),pred=int(p[i].sum()),overlap=int((g[i]&p[i]).sum())))
 save('audit/'+mode+'_'+k+'.json',r)
