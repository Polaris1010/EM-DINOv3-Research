from core import *
for k in V:
 if 'pyra' not in k:continue
 q=props(k)
 g,v=gt(k)
 seg=np.load(T/(k+'_seg.npy'),mmap_mode='r')[0]
 co=[a+np.minimum(b-a-1,((np.arange(n)+.5)*(b-a)/n).astype(int)) for (a,b),n in zip(q['bbox_used_for_cropping'],seg.shape)]
 ok=seg>=16384
 print(k,v.shape,ok.shape,v.mean(),ok.mean(),np.sum(ok!=v[np.ix_(*co)]),np.sum(ok&~v[np.ix_(*co)]),flush=True)
 for w in [3,5,9]:
  s=nd.minimum_filter(v,size=w,mode='nearest')[np.ix_(*co)]
  print(w,np.sum(ok!=s),np.sum(ok&~s))
