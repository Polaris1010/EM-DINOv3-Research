from regions import *
def label(f):
 dest=A/'hidden_score'/(f.stem+'.json')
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
  if scope is None:continue
  keep,target,cut=scope
  region=ndi.find_objects(keep.astype('u1'))[0]
  def total(x):
   pp=x[(slice(None),)+region].copy();pp[0][~keep[region]]=0
   return inspect(target[region],pp,t,sp)
  u,v=total(on),total(hybrid)
  def roi(x):return inspect(gt[large],x[(slice(None),)+large],t,sp)['PQ3D']
  delta={k:u[k]-v[k] for k in ('PQ3D','TP','FP','FN','sum_matched_IoU','Merge','Split','foreground','Dice3D')}
  rows.append(dict(kind=kind,center=c.tolist(),censored=bool(cut),delta=delta,local=roi(on)-roi(hybrid),pixel=float(dif.mean()),contact=float((w*dif).mean()),weighted_vote=float((w*(expit(10*dif)-.5)).mean()),on=u,off=v))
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

if __name__=='__main__':
 import psutil,concurrent.futures
 (A/'hidden_score').mkdir(exist_ok=True)
 def batch():
  with concurrent.futures.ProcessPoolExecutor(2) as pool:
   list(pool.map(label,sorted((A/'hidden').glob('*.npz'))))
 batch()
 if not (A/'hidden/READY').exists() and psutil.pid_exists(3539960):
  psutil.Process(3539960).wait()
 assert (A/'hidden/READY').exists()
 batch()
 (A/'hidden_score/DONE').touch()
import numpy as np,json,csv
from collections import Counter,defaultdict
from pathlib import Path
A=Path(__file__).parent
def report(d):
 rs=[]
 for p in (A/d).glob('*.json'):
  k,j,t=p.stem.rsplit('-',2)
  for r in json.loads(p.read_text()):
   rs.append(dict(key=k,index=j,step=t,kind=r['kind'],censored=r['censored'],pixel=r['pixel'],contact=r['contact'],vote=r['weighted_vote'],local=r['local'],**r['delta']))
 if not rs:return
 with (A/(d+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
 print(d,len(rs))
 for c in [0,1]:
  subset=[r for r in rs if r['censored']==c]
  a=[r for r in subset if abs(r['PQ3D'])>1e-8]
  print('censored',c,len(subset),'nonzero',len(a),Counter(np.sign(r['PQ3D']) for r in a),'sources',Counter(r['key'] for r in a))
  for v in ['pixel','contact','vote','local']:
   print(v,sum(r[v]*r['PQ3D']<0 for r in a),sum(r[v]*r['PQ3D']>0 for r in a))
  print('disjoint signs',sum(r['Merge']*r['Split']<0 for r in subset))
  gr=defaultdict(list)
  for r in a:gr[r['key'],r['index'],r['kind']].append(r['PQ3D'])
  print('region',len(gr),'multi',sum(len(x)>1 for x in gr.values()),'flip',sum(min(x)<0<max(x) for x in gr.values()))
if __name__=='__main__':report('hidden_score')

