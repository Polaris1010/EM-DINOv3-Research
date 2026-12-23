from regions import *
def label(f):
 dest=A/'expanded'/(f.stem+'.json')
 if dest.exists():return
 p=np.load(f)
 gt=p['gt'];lab=p['lab']
 y=np.stack([(lab&4096)>0,(lab&8192)>0,(lab&4095)/4095])
 t=read(R/'bcd_internal_lock.json')['thresholds']
 sp=p['sp']
 a,b=p['on'],p['off']
 on,off=expit(a),expit(b)
 ref=np.load(f.with_name(f.stem.rsplit('-',1)[0]+'-10000.npz'))
 assert np.array_equal(p['starts'],ref['starts']) and np.array_equal(gt,ref['gt'])
 rows=[]
 for kind,c in proposals(gt,expit(ref['on']),expit(ref['off'])):
  omega=box(c,[5,12,12],gt.shape);q=(slice(None),)+omega
  large=box(c,[14,32,32],gt.shape)
  hybrid=on.copy();hybrid[q]=off[q]
  dif=local_loss(b[q],y[q])-local_loss(a[q],y[q])
  w=np.ones_like(dif);w[1:]+=5*((y[q][1]>.5)&(y[q][2]<.25))
  scope=closure(gt,on,hybrid,omega,min(t[0],t[-1]))
  if scope is None:continue
  keep,target,cut=scope
  region=ndi.find_objects(keep.astype('u1'))[0]
  def total(x):
   pp=x[(slice(None),)+region].copy();pp[0][~keep[region]]=0
   return inspect(target[region],pp,t,sp)
  u,v=total(on),total(hybrid)
  def roi(x):return inspect(gt[large],x[(slice(None),)+large],t,sp)['PQ3D']
  delta={k:u[k]-v[k] for k in ('PQ3D','TP','FP','FN','sum_matched_IoU','Merge','Split','foreground','Dice3D')}
  rows.append(dict(kind=kind,center=c,censored=bool(cut),delta=delta,local=roi(on)-roi(hybrid),pixel=float(dif.mean()),contact=float((w*dif).mean()),weighted_vote=float((w*(expit(10*dif)-.5)).mean()),on=u,off=v))
 dump(dest,rows)
 print(f.stem,len(rows),sum(not x['censored'] for x in rows),flush=True)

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

