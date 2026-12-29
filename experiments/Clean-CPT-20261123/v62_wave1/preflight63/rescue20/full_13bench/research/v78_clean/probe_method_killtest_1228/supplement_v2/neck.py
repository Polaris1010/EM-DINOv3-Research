from interfaces_cpu import *
# Geometrically narrowed sections relative to both flanks. Independent of probability and segmentation outcome.
def one(c):
 g,ok=gt(c);C=probs('H-16',c)[1];sp=np.array(cases[c]['header_spacing_nm_zyx'].split('×'),float)
 h=np.zeros(65536,'i8');s=0
 for i,sl in enumerate(nd.find_objects(g),1):
  if sl is None:continue
  q=g[sl]==i
  if q.sum()<6:continue
  pad=np.pad(q,1)
  dist=nd.distance_transform_edt(pad,sampling=sp)[1:-1,1:-1,1:-1]
  # invalid/crop-adjacent radius is censored
  for ax,L in enumerate(sp):
   k=max(2,round(48/L))
   if q.shape[ax]<2*k+2:continue
   a=np.moveaxis(dist,ax,0);m=a>0
   mid=(a[k:-k-1]+a[k+1:-k])/2
   good=np.minimum(a[:-2*k-1],a[2*k+1:])>=mid+sp.min()
   good &= mid<=48
   if not good.any():continue
   for j in range(1,2*k+1):good &= m[j:len(m)-2*k-1+j]
   if good.any():
    v=np.moveaxis(C[sl],ax,0);f=((v[k:-k-1][good]+v[k+1:-k][good])*.5).astype('d')
    h+=np.bincount(np.rint(f*65535).astype('i8'),minlength=65536);s+=f.sum()
 u=np.load(c+'.hist.npz');hh=u['h'];ss=u['s']
 hh[2]+=hh[3]-h;hh[3]=h;ss[2]+=ss[3]-s;ss[3]=s
 assert hh.min()>=0
 np.savez(c+'.narrow.npz',h=hh,s=ss)
 print(c,h.sum())
if __name__=='__main__':
 with ProcessPoolExecutor(6) as pool:list(pool.map(one,V))

