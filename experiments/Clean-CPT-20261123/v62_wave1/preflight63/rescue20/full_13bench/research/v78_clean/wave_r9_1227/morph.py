from base8 import *
from plan import timewait,mem
A=Y/'attribution'
def calc(k):
 sp=spacing(k)
 v,q=gt(k);v[~q]=0
 boxes=nd.find_objects(v)
 n0=np.array(v.shape)
 rows=[]
 for i,bb in enumerate(boxes,1):
  if not bb:continue
  z0=np.array([x.start for x in bb])
  bb1=tuple(slice(max(0,b.start-1),b.stop+1) for b in bb)
  p=np.array([(int(x.start==0),int(x.stop==n)) for x,n in zip(bb,n0)])
  a=np.pad(v[bb1],p);ok=np.pad(q[bb1],p)
  m=a==i;cnt=int(m.sum())
  coord=np.argwhere(m)
  xyz=(coord.mean(0)+z0-1)[::-1].tolist()
  cov=np.cov(coord.T*sp[:,None]) if cnt>2 else np.zeros((3,3))
  e=np.sqrt(np.maximum(np.linalg.eigvalsh(cov),0))
  del coord
  area=unknown=0.;contact=np.zeros_like(m);adj=set();cs=[0.]*3
  for d in range(3):
   unit=sp.prod()/sp[d]
   for shift in [-1,1]:
    nb=np.roll(a,shift,d);support=np.roll(ok,shift,d)
    area+=unit*(m&support&(nb!=i)).sum()
    unknown+=unit*(m&~support).sum()
    c=m&support&(nb>0)&(nb!=i)
    cs[d]+=unit*c.sum();contact|=c;adj.update(np.unique(nb[c]).tolist())
  complete=unknown==0
  r=dict(case=k,source=k.split('_')[0],id=i,n=cnt,vol=cnt*sp.prod(),spacing=sp.tolist(),small=int(cnt<math.ceil(15e6/sp.prod())),complete=int(complete),edge=int(p.any()),xyz=xyz,zLayers=m.any((1,2)).sum(),zDiff=m.shape[0]-3,zSpan=(m.shape[0]-2)*sp[0],area=area,unknown=unknown,surface_volume=area/(cnt*sp.prod()),contact=sum(cs)/area if area else None,neighbors=len(adj),XY=cs[1]+cs[2],Z=cs[0],LM=e[2]/e[1] if e[1]>1e-7 else None,LS=e[2]/e[0] if e[0]>1e-7 else None)
  # only observed complement is zero, never treat outside as known
  obs=ok&~m
  r.update(peak=None,physical=None,contactGap=None,norm=None,contactNorm=None,reason='truncated' if not complete else '')
  if obs.any():
   t=nd.distance_transform_edt(~obs,sampling=sp)
   if complete:r['peak']=t[m].max()
   else:r['observedComplementPeak']=t[m].max()
   if complete:
    d=nd.distance_transform_edt(~obs);d[contact]=0;d/=max(1,d.max())
    total=joint=num=nct=sn=cn=0
    for z in np.where(m.any((1,2)))[0]:
     if not obs[z].any():continue
     b=nd.distance_transform_edt(~obs[z],sampling=sp[1:])-t[z]
     assert b[m[z]].min()>=-1e-6
     h=nd.distance_transform_edt(~obs[z])
     h[nd.binary_dilation((a[z]>0)&~m[z])]=0
     l=h/max(1,h[m[z]].max())-d[z]
     total+=b[m[z]].sum();joint+=b[contact[z]].sum()
     sn+=l[m[z]].sum();cn+=l[contact[z]].sum()
     num+=m[z].sum();nct+=contact[z].sum()
    if num:r.update(physical=total/num,norm=sn/num,contactGap=joint/nct if nct else None,contactNorm=cn/nct if nct else None)
  rows.append(r)
 table(A/(k+'_shape.csv'),rows)
 print(k,len(rows),sum(x['complete'] for x in rows))
if __name__=='__main__':
 for k in V:
  while mem()<130:timewait(60)
  if not (A/(k+'_shape.csv')).exists():calc(k)
 table(A/'morphology.csv',[x for k in V for x in csv.DictReader((A/(k+'_shape.csv')).open())])
