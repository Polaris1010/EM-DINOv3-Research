from core import *
import numpy as np
from collections import defaultdict,Counter
from statistics import mean
import math
P=Path('f5')
raw=tab(P/'per_plane.csv')
idx={(r['arm'],r['seed'],r['case'],r['z'],r['context'],r['view'],r['GTpolicy']):r for r in raw}
planes=tab(P/'planes.csv')
cases={r['case']:r['source'] for r in planes}
seeds=['15','16','17'];arms=['H','PIB','IB'];vs=['R0-2D-V0','R7-2D-V0']
expected={(a,s,r['case'],r['z'],c,v,g) for a,s,r,c,v,g in itertools.product(arms,seeds,planes,['REAL','REPEAT'],vs,['native','split4'])}
assert set(idx)==expected and len(idx)==len(raw)==3960
z=tab(P/'coverage.csv')
assert len(z)==len(planes)==55
pairs=tab(P/'pair_hashes.csv')
assert len({(r['model'],r['case'],r['z']) for r in pairs})==len(pairs)==495
for r in pairs:
 assert r['CNN_REAL']==r['CNN_REPEAT']==r['center_sha'] and r['VFM_REAL']==r['VFM_REPEAT']
 assert r['checkpoint']==read('audit/plan.yaml')['weight_sha'][r['model']]
for r in raw:
 n=int(r['GT'])+int(r['pred'])
 assert int(r['GT'])==int(r['TP'])+int(r['FN']) and int(r['pred'])==int(r['TP'])+int(r['FP'])
 if n==0:assert not r['PQ']
 else:assert abs(2*float(r['matched_iou'])/n-float(r['PQ']))<1e-10
source=tab(P/'source_effects.csv');effects=tab(P/'effects.csv');sset=sorted(set(cases.values()))
assert len(sset)==8
rng=np.random.default_rng(20270102);resamples=rng.integers(0,8,(10000,8))
data=[]
for r in effects:
 if r['seed']!='mean':continue
 a=[x for x in source if all(x[k]==r[k] for k in ('GTpolicy','view','metric'))]
 assert len(a)==24
 vals=np.array([mean(float(x['pp']) for x in a if x['source']==y) for y in sset])
 boot=vals[resamples].mean(1)
 assert abs(vals.mean()-float(r['pp']))<1e-8
 l,h=np.percentile(boot,[2.5,97.5])
 data.append(dict(r,p025=l,p975=h,seed=20270102,unit='whole source incl all seeds',B=10000))
write(P/'cluster_sensitivity.csv',data)
# Denominator sensitivity. Represent NA explicitly for any 55-plane mean with a missing score.
rows=[]
for m,s,v,g in itertools.product(arms,seeds,vs,['native','split4']):
 d=defaultdict(list)
 for x in planes:
  k=x['case']
  a,b=[idx[m,s,k,x['z'],u,v,g]['PQ'] for u in ['REAL','REPEAT']]
  if a and b:d[k].append(float(b)-float(a))
 assert len(d)==11
 w=100*mean(mean(mean(vs1) for k,vs1 in d.items() if cases[k]==src) for src in sset)
 n=sum(map(len,d.values()))
 rows.append(dict(arm=m,seed=s,view=v,GTpolicy=g,total=55,defined=n,finite_pairs_delta_pp=w,strict_55_delta_pp=w if n==55 else None))
write(P/'denominator_sensitivity.csv',rows)
for pol in ['native','split4']:
 for v in vs:
  a=[r for r in rows if r['GTpolicy']==pol and r['view']==v]
  print('denom',pol,v,Counter(r['defined'] for r in a))
# Count all actual invocations and time separately from coverage
res=[]
for seed in seeds:
 for arm in arms:
  m=arm+'-'+seed;d=[x for x in pairs if x['model']==m]
  check=read(P/m/'selfcheck.json');assert check['same'] and check['model']==m
  res.append(dict(model=m,seed=seed,pairs=len(d),logical_inputs=2*len(d),reuse=0,selfcheck_calls=1,main_calls=sum(2*math.ceil(int(r['tiles'])/2) for r in d),seconds=sum(float(r['seconds']) for r in d),peak_reserved_GiB=max(float(r['peak']) for r in d),natural_constant=sum(float(r['max_diff'])==0 for r in d),device=check['device']))
write(P/'cost.csv',res)
print('seconds, calls, peak, constant pairs',sum(x['seconds'] for x in res),sum(x['main_calls'] for x in res),max(x['peak_reserved_GiB'] for x in res),sum(x['natural_constant'] for x in res))
islands=tab(P/'gt_islands.csv');print('multi-island sections',sum(int(q['multi']) for q in islands),sum(int(q['GT']) for q in islands))
print('double empty',sum(not r['PQ'] for r in raw),sum(r['PQ'] and float(r['PQ'])==0 or False for r in raw))

