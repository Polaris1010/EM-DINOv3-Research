from geo import *
rows=[]
for k in V:
 assert read(G/(k+'.audit'))['bad']==0
 gt0,valid=gt(k)
 seg=np.load(T/(k+'_seg.npy'),mmap_mode='r')[0]
 co=[a+np.minimum(b-a-1,((np.arange(n)+.5)*(b-a)/n).astype(int)) for (a,b),n in zip(props(k)['bbox_used_for_cropping'],seg.shape)]
 ids=gt0[np.ix_(*co)].astype('i4');del gt0,valid
 ok=seg>=16384;ids[~ok]=0
 skip=set(np.unique(ids[~nd.binary_erosion(ok)]))
 for i,box in enumerate(nd.find_objects(ids),1):
  if not box or i in skip: continue
  b=tuple(slice(s.start-1,s.stop+1) for s in box)
  g=ids[b];m=g==i;other=(g>0)&~m
  touch=m&nd.binary_dilation(other)
  d3=(seg[b]&4095)/4095.
  h=fields(m,[1,1,1])[1]
  xy=nd.binary_dilation(other,structure=np.pad(nd.generate_binary_structure(2,1)[None],((1,1),(0,0),(0,0))))
  h[xy]=0
  h/=np.maximum(1,h.max(axis=(1,2),keepdims=True))
  h=np.rint(h*4095)/4095
  flip=(h>.25)&(d3<=.25)
  rows.append(dict(case=k,i=i,n=m.sum(),conflict=(m&flip).sum(),contact=touch.sum(),contact_conflict=(touch&flip).sum(),violation=((d3>h+1e-6)&m).sum(),peak=(d3-h)[m].max()))
 print(k,len(rows),flush=True)
table(G/'labelgrid.csv',rows)
