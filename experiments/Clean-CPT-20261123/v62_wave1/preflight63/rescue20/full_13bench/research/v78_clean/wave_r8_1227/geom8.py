from base8 import *
assert not os.getenv('CUDA_VISIBLE_DEVICES')
import cc3d
G=Y/'geometry'
for k in V:
 if (G/(k+'.ok')).exists():continue
 v,ok=gt(k);sp=spacing(k)
 v[~ok]=0
 clipped=set(np.unique(v[~nd.binary_erosion(ok)]))
 rows=[];ds=[np.zeros(v.shape,'f4') for i in range(3)]
 for i,box in enumerate(nd.find_objects(v),1):
  if not box:continue
  b=tuple(slice(max(0,s.start-1),s.stop+1) for s in box)
  m=v[b]==i
  # observed support, one zero halo. Truncated objects give lower bounds only.
  d=nd.distance_transform_edt(np.pad(m,1),sampling=sp)[1:-1,1:-1,1:-1]
  a=nd.distance_transform_edt(np.pad(m,1))[1:-1,1:-1,1:-1]
  a[nd.binary_dilation((v[b]>0)&~m)]=0
  a/=max(1,a.max())
  peak=float(d.max())
  p=np.minimum(1,d/187.78);q=-np.expm1(d*(math.log(.75)/46.945))
  assert np.array_equal(p>.25,q>.25) and np.array_equal(p.astype('f4')>.25,q.astype('f4')>.25)
  r=dict(case=k,id=i,complete=int(i not in clipped),n=int(m.sum()),vol=m.sum()*np.prod(sp),peak=peak,passD=peak>46.945)
  for j,t in enumerate([a,p,q]):
   ds[j][b][m]=t[m]
   r[f'g{j}vox']=int((t>.25).sum())
   r[f'g{j}cc']=cc3d.connected_components(t>.25,return_N=True)[1]
  rows.append(r)
 table(G/(k+'.csv'),rows)
 for j,t in enumerate(ds):
  tmp=G/(k+str(j)+'.tmp.npy');np.save(tmp,t);tmp.replace(G/(k+str(j)+'.npy'))
 dump(G/(k+'.ok'),dict(objects=len(rows)))
 print(k,len(rows))
table(G/'instance_edt.csv',[x for k in V for x in csv.DictReader((G/(k+'.csv')).open())])
