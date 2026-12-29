import os,sys,time,math,json,csv,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
U=Path(__file__).resolve().parent
def env(k):return Path(os.environ[k])
sys.path[:0]=[str(env('y')),str(env('f')/'v76/ME2_official_dev_23_11')]
from data78 import ts,mb78,keys,path
import revised_sources as rs
V=rs.fold['val']
models=['P0_FG1_10k','R11_FG1_10k']
allkeys=V+keys+[ts.pyra]
configs=[(50,25),(40,25),(30,25),(20,25),(50,35),(50,45)]
def folder(j,k):
 return (env('hz'[j==0])/'val'/(models[j]+'_'+k)) if k in V else path(models[j],k)
def loadgt(k):
 assert k in allkeys
 if k in V:
  _,a,*b=rs.check(k)
  gt=np.asarray(a.dataobj).transpose(2,1,0).copy(order='C')
  ok=np.asarray(b[0].dataobj).transpose(2,1,0) if b else None
  spacing=list(map(float,rs.cases[k]['header_spacing_nm_zyx'].split('×')))
 elif k in mb78.M:
  gt=mb78.load78(k,False);ok=None;spacing=mb78.sp78[k]
 else:
  gt=ts.load24(k,'instances');ok=ts.load24(k,'mask');spacing=ts.spacing(k)
 ok=np.ones(gt.shape,bool) if ok is None else np.ascontiguousarray(ok>0)
 return gt,ok,spacing
def probs(j,k):
 p=folder(j,k)
 assert (p/'SCORED').is_file()
 return [np.load(p/f'{i}.npy',mmap_mode='r') for i in range(3)]
def put(p,v):
 t=p.with_suffix('.part')
 with t.open('x') as f:json.dump(v,f,default=lambda x:x.item())
 t.rename(p)
def table(p,a):
 if not a:return
 t=p.with_suffix('.part')
 with t.open('x') as f:
  w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
 t.rename(p)
def tag(j,k,c=50,d=25):return U/'jobs'/f'{k}_{j}_{c}_{d}.json'
def graph(gt,ok,lab):
 h=defaultdict(set)
 for i in range(len(gt)):
  m=(gt[i]>0)&(lab[i]>0)&ok[i]
  if m.any():
   for q in np.unique((gt[i][m].astype('int64')<<32)+lab[i][m]):
    h[int(q>>32)].add(int(q&4294967295))
 return h
def shared(h):
 import itertools
 inv=defaultdict(set)
 for i,a in h.items():
  for j in a:inv[j].add(i)
 return {tuple(sorted(t)) for v in inv.values() for t in itertools.combinations(v,2)}
def plain(h):return {int(i):sorted(a) for i,a in h.items()}
