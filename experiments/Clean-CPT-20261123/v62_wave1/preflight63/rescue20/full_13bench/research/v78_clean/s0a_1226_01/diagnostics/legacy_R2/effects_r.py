from regions import *
def label(f):
 dest=destdir/(f.stem+'.json')
 if dest.exists():return
 h=np.load(f);p=np.load(A/'wide'/f.name)
 gt=p['gt'];lab=p['lab']
 y=np.stack([(lab&4096)>0,(lab&8192)>0,(lab&4095)/4095])
 t=read(R/'bcd_internal_lock.json')['thresholds']
 sp=p['sp']
 a=p['on'];on=expit(a)
 rows=[]
 for kind,c,b in zip(h['keys'],h['points'],h['off']):
  kind=str(kind)
  omega=box(c,[5,12,12],gt.shape);q=(slice(None),)+omega
  large=box(c,[14,32,32],gt.shape)
  hybrid=expit(b)
  dif=local_loss(b[q],y[q])-local_loss(a[q],y[q])
  w=np.ones_like(dif);w[1:]+=5*((y[q][1]>.5)&(y[q][2]<.25))
  scope=closure(gt,on,hybrid,omega,min(t[0],t[-1]))
  if scope is None:
   rows.append(dict(kind=kind,center=c.tolist(),empty=True));continue
  keep,target,cut=scope
  region=ndi.find_objects(keep.astype('u1'))[0]
  def total(x):
   pp=x[(slice(None),)+region].copy();pp[0][~keep[region]]=0
   return inspect(target[region],pp,t,sp)
  u,v=total(on),total(hybrid)
  def roi(x):return inspect(gt[large],x[(slice(None),)+large],t,sp)['PQ3D']
  delta={k:u[k]-v[k] for k in ('PQ3D','TP','FP','FN','sum_matched_IoU','Merge','Split','foreground','Dice3D')}
  rows.append(dict(kind=kind,center=c.tolist(),window=f.stem,gpu_seconds_group=float(h['seconds']),stage=stage,ids=[int(x) for x in np.unique(target) if x],censored=bool(cut),delta=delta,local=roi(on)-roi(hybrid),pixel=float(dif.mean()),contact=float((w*dif).mean()),weighted_vote=float((w*(expit(10*dif)-.5)).mean()),on=u,off=v))
 dump(dest,rows)
 print(f.stem,len(rows),sum(not x.get('censored',True) for x in rows),flush=True)

def closure(gt,on,off,omega,t):
 # Follow prediction-support components and actual overlap edges, never GT-GT contact alone.
 cc,n=ndi.label((on[0]>t)|(off[0]>t),structure=np.ones((3,3,3)))
 ids=np.unique(cc[omega]);ids=ids[ids>0]
 g=np.unique(gt[omega]);g=g[g>0]
 if not len(ids) and not len(g):return None
 while True:
  keep=np.isin(cc,ids)|np.isin(gt,g)
  i=np.unique(cc[keep]);i=i[i>0]
  h=np.unique(gt[keep]);h=h[h>0]
  if len(i)==len(ids) and len(g)==len(h):break
  ids,g=i,h
 return keep,np.where(keep,gt,0),bool(faces(keep).any())


import psutil,sys
stage=int(sys.argv[1]);dr=A/'R2'/('stage'+str(stage))
destdir=dr/'score'
destdir.mkdir(exist_ok=True)
def batch():
 for f in sorted(dr.glob('*.npz')):label(f)
pid=int(sys.argv[2])
watch=psutil.Process(pid) if psutil.pid_exists(pid) else None
batch()
if watch and not (dr/'READY').exists():watch.wait()
assert (dr/'READY').exists()
batch()
assert len(list(dr.glob('*.npz')))==len(list(destdir.glob('*.json')))
(destdir/'READY').touch()
