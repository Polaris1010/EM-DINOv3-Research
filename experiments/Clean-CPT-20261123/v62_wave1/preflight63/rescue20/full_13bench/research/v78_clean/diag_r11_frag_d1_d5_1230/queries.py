from core import *
import traceback
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import linear_sum_assignment
A=Path(os.environ['out']);P=Path(os.environ['preD']);W=Path(os.environ['w'])
def job(k):
 assert k in V
 try:
  sp=spacing(k)
  raw=np.ascontiguousarray(np.asarray(rs.nib.load(rs.paths(k)[0]).dataobj).T)
  mu=raw.mean(dtype='d');sd=raw.std(dtype='d')
  assert sd>0
  selected=[];patches=[];count=[]
  for seed in (16,17,15):
   name='IB-'+str(seed)+'_'+k
   ds=read(P/(name+'.json'))
   shape=tuple(ds['shape']);assert raw.shape==shape
   a=np.load(P/(name+'.npz'))
   ix,g,p=(a[f] for f in ('ix','gt','p'))
   table0=list(csv.DictReader((P/(str(seed)+'_'+k+'.csv')).open()))
   dom=np.zeros(len(ds['vol']),np.int32)
   for r in table0:
    if r['arm']=='IB' and r['view']=='V0' and r['edges']:
     for kv in r['edges'].split('|'):
      j,n=map(int,kv.split(':'))
      if 2*n>ds['vol'][j] and 10*n>=int(r['n']):dom[j]=int(r['gt'])
   seg=np.zeros(shape,np.int32)
   keep=(dom[p]==g)&(p>0);seg.ravel()[ix[keep]]=p[keep]
   del ix,g,p,keep
   # faces; keep direct 6-neighbor interfaces in corresponding GT(s)
   faces=[]
   for ax in range(3):
    left=seg.swapaxes(0,ax)
    for z in range(0,len(left)-1,24):
     f=left[z:z+24][:len(left)-1-z];h=left[z+1:z+25]
     ijk=np.argwhere((f!=h)&(f>0)&(h>0))
     if not len(ijk):continue
     j=f[tuple(ijk.T)];l=h[tuple(ijk.T)]
     ijk[:,0]+=z;ijk[:,[0,ax]]=ijk[:,[ax,0]]
     faces.append(np.column_stack([np.minimum(j,l),np.maximum(j,l),ijk,np.full(len(l),ax)]))
   if not faces:continue
   ff=np.concatenate(faces);ff=ff[np.lexsort((ff[:,1],ff[:,0]))]
   ids,starts,ns=np.unique(ff[:,:2],axis=0,return_index=True,return_counts=True)
   boxes=nd.find_objects(seg);cores={}
   def center(j):
    if j in cores:return cores[j]
    sl=boxes[j-1];region=seg[sl]==j
    # pure central token with one-voxel XY margin, no padding in the token
    er=nd.minimum_filter(region,size=(1,18,18),mode='constant',cval=0)
    if not er.any():cores[j]=None;return None
    d=nd.distance_transform_edt(np.pad(region,1),sampling=sp)[1:-1,1:-1,1:-1]
    d[~er]=0;v=np.unravel_index(d.argmax(),d.shape)
    pt=np.array(v)+[t.start for t in sl]
    z,y,x=pt
    assert (seg[z,y-8:y+8,x-8:x+8]==j).all()
    cores[j]=pt
    return pt
   pool=[[],[]]
   for (j,l),start,n in zip(ids,starts,ns):
    a1=center(j);a2=center(l)
    if a1 is None or a2 is None:continue
    face=ff[start:start+n];xyz=face[:,2:5]
    q=xyz[np.argmin(np.square((xyz-xyz.mean(0))*sp).sum(1))]
    width=float(np.sqrt(np.sum(sp.prod()/sp[face[:,5]])))
    dist=float(np.linalg.norm((a1-a2)*sp))
    assert dist>0
    same=int(dom[j]==dom[l])
    pool[same].append((j,l,width,dist,q,a1,a2))
   count.append([seed,len(ids),len(pool[1]),len(pool[0])])
   if not all(pool):continue
   values=[np.log(np.array([[t[2],t[3]] for t in p])) for p in pool]
   delta=abs(values[1][:,None,:]-values[0][None,:,:])
   cost=delta.sum(2);bad=delta.max(2)>math.log(2)
   cost[bad]=1e5
   ii,jj=linear_sum_assignment(cost)
   path=(Path(os.environ['x']) if seed==17 else W)/'cache'/name
   bcd=[np.load(path/f'{q}.npy',mmap_mode='r') for q in range(3)]
   for i,j in zip(ii,jj):
    if bad[i,j]:continue
    for y0,idx in [(1,i),(0,j)]:
     j1,j2,width,dist,q,a1,a2=pool[y0][idx]
     row=dict(case=k,source=k.split('_')[0],seed=seed,pair=str(seed)+'_'+str(i),same=y0,width=width,dist=dist,p1=j1,p2=j2,gt1=dom[j1],gt2=dom[j2])
     for u,pt in enumerate([q,a1,a2]):
      z,y,x=pt
      row['zyx'+str(u)]='/'.join(map(str,pt))
      def refl(a,L):
       r=np.arange(a-72,a+72)%(2*L-2);return np.minimum(r,2*L-2-r)
      patches.append(((raw[z][np.ix_(refl(y,shape[1]),refl(x,shape[2]))].astype('f')-mu)/sd).astype('f2'))
      box=tuple(slice(max(0,int(t)-w),int(t)+w+1) for t,w in zip(pt,[1,3,3]))
      for t,img in enumerate(bcd):
       vv=img[box];key='bcd'+str(u)+str(t)
       for f,fn in enumerate([np.mean,np.std,np.min,np.max]):row[key+str(f)]=float(fn(vv))
     selected.append(row)
   del seg
  dump(A/(k+'.query'),dict(pairs=selected,counts=count))
  np.save(A/(k+'.patch.npy'),np.array(patches))
  print(k,count,len(selected),flush=True)
 except Exception:traceback.print_exc()
with ProcessPoolExecutor(5) as pool:list(pool.map(job,V))

