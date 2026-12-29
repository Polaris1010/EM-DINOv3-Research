from core import *
assert not os.environ.get('CUDA_VISIBLE_DEVICES')
G=U/'geometry'
def fields(m,sp):
 z=nd.distance_transform_edt(np.pad(m,1),sampling=sp)[1:-1,1:-1,1:-1]
 y=np.zeros_like(z)
 for i,t in enumerate(m):
  if t.any():y[i]=nd.distance_transform_edt(np.pad(t,1),sampling=sp[1:])[1:-1,1:-1]
 return z,y
def synth():
 z,y,x=np.indices((21,31,31))-np.array([10,15,15])[:,None,None,None]
 for n,t in enumerate([(abs(z)<2)&(y*y+x*x<81),x*x+y*y+z*z<81,(x-z)**2+y*y<16,x*x+y*y+z*z<49,((x<0)&(x>-8)&(abs(y)<5)&(abs(z)<4))]):
  d,e=fields(t,[30 if n==3 else 8,8,8])
  assert np.max(d-e)<=1e-6
  print('synthetic',n,(d-e).max())
def complete(k,train):
 g,ok=gt(k,train)
 g[~ok]=0
 bad=~nd.binary_erosion(ok,structure=nd.generate_binary_structure(3,1))
 exc=set(np.unique(g[bad]))
 for n,sl in enumerate(nd.find_objects(g),1):
  if sl is None:continue
  if n in exc:yield n,None,None,None;continue
  b=tuple(slice(s.start-1,s.stop+1) for s in sl)
  m=g[b]==n
  if not all(ok[b][nd.binary_dilation(m)]):yield n,None,None,None;continue
  yield n,m,g[b],b
def cap():
 hist=Counter();rows=[]
 for k in rs.fold['train']:
  c=Counter();skip=count=0
  for n,m,g,b in complete(k,True):
   if m is None:skip+=1;continue
   count+=1
   v=nd.distance_transform_edt(m,sampling=spacing(k))[m]
   a,f=np.unique(v,return_counts=True)
   c.update(dict(zip(a,f)))
  hist.update(c)
  rows.append(dict(case=k,complete=count,excluded=skip,voxels=sum(c.values())))
  print(k,rows[-1],flush=True)
 a=sorted(hist);ix=np.searchsorted(np.cumsum([hist[x] for x in a]),math.ceil(.95*sum(hist.values())))
 table(G/'train.csv',rows)
 dump(G/'R.json',dict(nm=a[ix],method='nearest rank train only',voxels=sum(hist.values())))
if __name__=='__main__':
 synth()
 if not (G/'R.json').exists():cap()
