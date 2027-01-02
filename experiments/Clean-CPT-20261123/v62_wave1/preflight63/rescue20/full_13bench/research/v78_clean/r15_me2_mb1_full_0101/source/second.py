from pre import *
from collections import defaultdict
import math,statistics as st
M=X/'metrics';t=X/'tem'
rr=tab(M/'per_case.csv')
a=tab(t/'per_image.csv')
def n(d,x):return float(d[x]) if d.get(x) else None
def same(q,r):assert abs(q-r)<1e-8,(q,r)
def avg(arr):return math.fsum(arr)/len(arr)
def sd(arr):
 z=avg(arr)
 return math.sqrt(math.fsum((x-z)**2 for x in arr)/(len(arr)-1))
d=defaultdict(dict);src={s['case_id']:s['dataset'] for s in tab(X/'audit/release.csv')}
for r in rr+a:
 k=r['case'];assert k not in d[r['model'],r['view']]
 d[r['model'],r['view']][k]=r
seeds=tab(M/'per_seed.csv');summ=tab(M/'summary.csv')
units={'ME2-10':10,'ME2-11':11,'ME2-8':11,'Pyra':1,'MB-1-3D6':6,'TEM-100':100,'MB-1-All7':7}
def rec(m,v,u,key):
 rows=d[m,v]
 me=[q for k,q in rows.items() if k in src]
 mb=[q for k,q in rows.items() if k not in src and (q['dataset']=='TEM-100')==(u=='TEM-100')]
 if u=='MB-1-All7':
  assert v!='R7-V15'
  te=rec(m,v.replace('-V0','-2D-V0'),'TEM-100',key)
  return avg([te]+[n(q,key) for q in mb])
 if u=='ME2-8':
  return avg([avg([n(q,key) for q in me if src[q['case']]==s]) for s in set(src.values())])
 b=me if u=='ME2-11' else [q for q in me if (src[q['case']]=='Pyra')==(u=='Pyra')] if u in ('ME2-10','Pyra') else mb
 assert len(b)==units[u]
 return avg([n(q,key) for q in b])
checks=[]
for q in summ:
 u=q['dataset'];v=q['view']
 records=[r for r in seeds if (r['dataset'],r['view'],r['arm'])==(u,v,q['arm'])]
 assert len(records)==(1 if q['arm'] in native else 3)
 for key in ['PQ','mSA','Dice']:
  values=[]
  for r in records:
   if r[key]:
    value=rec(r['model'],v,u,key)
    same(value,float(r[key]));values.append(value)
  if len(values)==len(records):
   same(avg(values),float(q[key]))
   if len(values)>1:same(sd(values),float(q[key+'_sd']))
  else:assert not q[key]
  checks.append(dict(dataset=u,arm=q['arm'],view=v,metric=key,complete=len(values),count=len(records)))
write(X/'audit/second_recompute.csv',checks)
print('independent arithmetic',len(checks))
