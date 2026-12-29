from geo import *
capnm=read(G/'R.json')['nm']
def audit(k):
 g,v=gt(k)
 q=props(k)
 seg=np.load(T/(k+'_seg.npy'),mmap_mode='r')[0]
 co=[a+np.minimum(b-a-1,((np.arange(n)+.5)*(b-a)/n).astype(int)) for (a,b),n in zip(q['bbox_used_for_cropping'],seg.shape)]
 ids=g[np.ix_(*co)].astype('i4')
 ok=(nd.minimum_filter(v,size=9,mode='nearest') if 'pyra' in k and not v.all() else v)[np.ix_(*co)]
 ids[~ok]=0
 assert np.array_equal(ok,seg>=16384)
 assert np.array_equal(ids>0,(seg&4096)>0)
 cnt=bad=0
 for i,bb in enumerate(nd.find_objects(ids),1):
  if not bb:continue
  sl=tuple(slice(max(0,b.start-1),b.stop+1) for b in bb)
  m=ids[sl]==i
  touch=nd.binary_dilation((ids[sl]>0)&~m)
  d=nd.distance_transform_edt(np.pad(m,1))[1:-1,1:-1,1:-1]
  d[touch]=0
  raw=np.rint(4095*d[m]/max(1,d.max())).astype(int)
  bad+=np.count_nonzero(raw!=(seg[sl][m]&4095));cnt+=len(raw)
 dump(G/(k+'.audit'),dict(voxels=cnt,bad=bad,sha=sha(T/(k+'_seg.npy'))))
 assert bad==0
def normalize(v,t):
 v=v.copy();v[t]=0
 return v/np.maximum(1,v.max(axis=(-1,-2),keepdims=True))
def run(k):
 v=spacing(k);K=math.ceil(15e6/np.prod(v));res=[];samples=[]
 P=[cached(m,k) for m in ['P','15','16']]
 rng=np.random.default_rng(20261227)
 for i,m,g,b in complete(k,False):
  if m is None:res.append(dict(case=k,id=i,complete=0));continue
  size=int(m.sum());xyz=np.nonzero(m)
  a,e=fields(m,v)
  clip3=np.minimum(a/capnm,1)
  clip2=np.minimum(e/capnm,1)
  maxerr=(clip3-clip2).max()
  assert maxerr<=1e-6
  other=(g>0)&~m
  xy=nd.maximum_filter(other,size=(1,3,3),footprint=None) if False else nd.binary_dilation(other,structure=np.pad(nd.generate_binary_structure(2,1)[None],((1,1),(0,0),(0,0))))
  z=nd.maximum_filter1d(other,3,axis=0)
  touch=m&(xy|z)

  d2=normalize(fields(m,[1,1,1])[1],xy)
  d3=nd.distance_transform_edt(m);d3[touch]=0;d3/=max(1,d3.max())
  r=dict(case=k,id=i,complete=1,n=size,clipmax=maxerr,clipbad=int(np.sum(clip3>clip2+1e-6)),maxerr=float((d3-d2).max()),bad=int((d3>d2+1e-6).sum()),zero_ok=size,center=int((d3>.25).sum()))
  for label,mask in [('fg',m),('touch',touch),('xy',touch&~z),('z',touch&~xy),('mixed',touch&xy&z)]:
   r[label]=int(mask.sum())
   for s,l,t in [('own',d2,d3),('phys',clip2,clip3)]:r[label+s]=int((mask&(l>.25)&(t<=.25)).sum())
  for mm,(B0,C0,D0) in zip(['P','15','16'],P):
   candidate=(B0[b]>.85)&(C0[b]<.5)&m
   pred=D0[b]
   r[mm+'bc']=int(candidate.sum());r[mm+'conf']=int((candidate&(d2>.25)&(d3<=.25)).sum())
   r[mm+'blind']=int(((pred<=d2)&(pred<=.25)&(d3>.25)).sum())
   r[mm+'lost']=int(((pred<=.25)&(d3>.25)).sum())
  if touch.any():
   coords=np.array(np.nonzero(touch)).T
   by=defaultdict(set)
   for l,(u,y,x) in enumerate(coords):
    for ax in range(3):
     for s in [-1,1]:
      q=[u,y,x];q[ax]+=s
      j=int(g[tuple(q)])
      if j and i!=j:by[j].add(l)
   for j,ind in by.items():
    pts=tuple(coords[sorted(ind)].T)
    direct=np.where(z[pts],np.where(xy[pts],2,1),0)
    for flag in (1,0):
     if not flag:
      eligible=np.flatnonzero(m&~touch&(d3<.05))
      if not len(eligible):eligible=np.flatnonzero(m&~touch)
      if not len(eligible):continue
      nn=min(len(ind),len(eligible));pts=np.unravel_index(rng.choice(eligible,nn,replace=False),m.shape)
     n=len(pts[0])
     samples.append(np.column_stack([np.full(n,l) for l in [i,j,size,flag]]+[direct[:n],d2[pts],d3[pts]]+[p[2][b][pts] for p in P]))
  res.append(r)

 table(G/(k+'.csv'),res)
 np.save(G/(k+'.npy'),np.concatenate(samples) if samples else np.empty((0,10)))
 print(k,len(res),time.ctime())
for k in sorted(V,key=lambda k:('beta' not in k and 'mossy' not in k,k)):
 if not (G/(k+'.audit')).exists():audit(k)
 if not (G/(k+'.npy')).exists():run(k)
