from regions import *
from pathlib import Path
import itertools
t=read(R/"bcd_internal_lock.json")["thresholds"]
import sys,psutil,os
w=A/'R2';stage=int(sys.argv[1]);root=w/('stage'+str(stage))
exec((A/'kappa.py').read_text().split('def value')[1].split('with (A/')[0].join(['def value','']))
def identity(p,g):
 b,c,d=expit(p)
 raw=(b>t[0])&(c<t[1])&(d>t[2])
 assert np.array_equal(raw,value(p)>0)
 s=ndi.label(raw,np.ones((3,3,3)))[0]
 drop(s,20);s[b<=t[-1]]=0
 excl=set();pur=[];vol=0
 for i,obj in enumerate(ndi.find_objects(s),1):
  if obj is None:continue
  x=g[obj][s[obj]==i];ids,n=np.unique(x[x>0],return_counts=True)
  if len(n):pur.append(n.max()/len(x))
  if len(n)==1:excl.add(ids[0]);vol+=len(x)
 return np.array([len(excl)/max(1,np.sum(np.unique(g)>0)),np.mean(pur) if pur else 0,vol,len(pur)])
def compute(f):
 dest=root/(f.stem+'.proxy.json')
 if dest.exists():return
 ref=np.load(A/'wide'/f.name);h=np.load(f)
 g=ref['gt'];a=ref['on'];rows=[]
 for k,c,b in zip(h['keys'],h['points'],h['off']):
  sl=box(c,[10,18,18],g.shape);z=g[sl];r=(slice(None),)+sl
  u,v=a[r],b[r]
  delta=identity(u,z)-identity(v,z)
  ps=[]
  for i,j,l,m in pair(z,[x for x in np.unique(z) if x]):
   x=measure(value(u),l,m);y=measure(value(v),l,m)
   ps.append([int(i),int(j),float((x[0]-y[0])*(1 if i==j else -1)),int(x[2]-y[2])])
  rows.append(dict(key=str(k),center=c.tolist(),pairs=ps,local_delta_ind_purity_volume_count=delta.tolist()))
 dump(dest,rows)
 print(f.stem,len(rows),flush=True)
def batch():
 for f in sorted(root.glob('*.npz')):compute(f)
pid=int(sys.argv[2]);proc=psutil.Process(pid) if psutil.pid_exists(pid) else None
batch()
if proc and not (root/'READY').exists():proc.wait()
assert (root/'READY').exists()
batch()
(root/'PROXY_READY').touch()
