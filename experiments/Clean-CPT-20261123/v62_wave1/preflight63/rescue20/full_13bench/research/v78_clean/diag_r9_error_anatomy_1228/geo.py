from official import *
def spacing(c):return np.array(cases[c]['header_spacing_nm_zyx'].split('×'),float)
def pre(c):
 g,ok=gt(c);sp=spacing(c);data={}
 n=load('H-16',c,'V0')[-1]
 assert dict(enumerate(np.bincount(g.ravel()))).keys()>=n.keys()
 steps=(g.shape[1]*g.shape[2],g.shape[2],1)
 co=defaultdict(list)
 for z in range(0,len(g),12):
  for ax in range(3):
   sl=[slice(z,z+12),slice(None),slice(None)];r=sl.copy()
   sl[ax]=slice(z,min(z+12,len(g)-1)) if ax==0 else slice(None,-1)
   r[ax]=slice(z+1,min(z+13,len(g))) if ax==0 else slice(1,None)
   a=g[tuple(sl)];b=g[tuple(r)]
   loc=np.nonzero((a!=b)&(a>0)&(b>0))
   ids=(np.minimum(a[loc],b[loc]).astype('int64')<<32)+np.maximum(a[loc],b[loc])
   if not len(ids):continue
   pos=np.ravel_multi_index(loc,g.shape)+z*steps[0]
   ix=np.argsort(ids)
   for sub in np.split(ix,1+np.where(np.diff(ids[ix])!=0)[0]):
    ab=int(ids[sub[0]]);i=ab>>32;j=ab&4294967295
    co[i,j].append(np.column_stack((pos[sub],pos[sub]+steps[ax],np.full(len(sub),ax))))
 for (i,j),l in co.items():data[f'p{i}_{j}']=np.vstack(l)
 for i,bb in enumerate(nd.find_objects(g),1):
  if not bb or i not in n:continue
  box=tuple(slice(max(0,b.start-1),b.stop+1) for b in bb)
  tgt=g[box]==i
  assert int(tgt.sum())==n[i]
  known=~tgt if ok is None else (~tgt)&ok[box]
  if not known.any():continue
  dist=nd.distance_transform_edt(~known,sampling=sp);dist[~tgt]=0
  sel=np.where(dist>=dist.max()*.7)
  I=np.ravel_multi_index(tuple(l+b.start for l,b in zip(sel,box)),g.shape)
  data['c'+str(i)]=I[::max(1,(I.size+4095)//4096)]
 np.savez(c+'.geo.npz',**data)
 print(c,len(co),time.ctime(),flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(4) as pool:list(pool.map(pre,V))

