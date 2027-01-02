from core import *
import numpy as np
import pandas as pd
import itertools
base=A/'f5'
new=X/'f5'
def compute(rows,file):
 df=pd.DataFrame(rows)
 indices=['seed','case','z','arm','view','context','GTpolicy']
 assert len(df)==5280 and not df.duplicated(indices).any()
 df.PQ=pd.to_numeric(df.PQ,errors='coerce')
 excluded=(df.case=='me2-jurkat_val01')&(df.z=='638')
 assert df.loc[~excluded].PQ.notna().all() and len(df[excluded])==96
 d=df[~excluded].copy()
 tag=['GTpolicy','view','seed','source','arm','context']
 case=d.groupby(tag+['case']).PQ.mean()
 src=case.groupby(level=tag).mean().unstack(['arm','context'])
 assert src.shape==(96,8) and src.notna().all().all()
 rows=[];detail=[];leaves=[];checks=[]
 names=['E','S','Z']
 arms={(0,0):'PH',(1,0):'H',(0,1):'PIB',(1,1):'IB'}
 weights={}
 for i,j,k in itertools.product([0,1],repeat=3):
  a=(arms[i,j],('REAL','REPEAT')[k])
  weights['_'.join(a)]={a:1}
 for dims in ('E','S','Z','ES','EZ','SZ','ESZ'):
  weights[dims]={(arms[i,j],('REAL','REPEAT')[k]):np.prod([2*v-1 if s in dims else .5 for s,v in zip(names,(i,j,k))])*100 for i,j,k in itertools.product([0,1],repeat=3)}
 for a in arms.values():weights['delta_'+a]={(a,'REPEAT'):100,(a,'REAL'):-100}
 for (policy,view),x in src.groupby(level=[0,1]):
  x=x.droplevel([0,1])
  for metric,w in weights.items():
   v=sum(x[k]*t for k,t in w.items())
   byseed=v.groupby(level=0).mean()
   bysource=v.groupby(level=1).mean()
   assert len(byseed)==3 and len(bysource)==8
   leave=[bysource.drop(s).mean() for s in bysource.index]
   err=abs(byseed.mean()-bysource.mean());assert err<1e-10
   if metric=='ESZ':
    diff=lambda a:x[(a,'REPEAT')]-x[(a,'REAL')]
    err=max(abs(v-100*(diff('IB')-diff('PIB')-diff('H')+diff('PH'))))
    assert err<1e-10
   q=dict(policy=policy,decoder=view.split('-')[0],metric=metric)
   def coef(t):
    return dict(mean=float(t.mean()),std=float(t.std(ddof=1)),**{'seed'+str(s):float(z) for s,z in t.items()})
   def win(t):return dict(positive=int((t>1e-8).sum()),zero=int((abs(t)<=1e-8).sum()),negative=int((t< -1e-8).sum()),positive_rate=float((t>1e-8).mean()))
   rows.append(dict(q,**coef(byseed),**win(bysource),loo_min=min(leave),loo_max=max(leave),unit='fraction' if len(w)==1 else 'pp'))
   for s,l in zip(bysource.index,leave):
    leaves.append(dict(q,omit=s,**coef(v[v.index.get_level_values('source')!=s].groupby(level=0).mean())))
    detail.append(dict(q,source=s,**coef(v.xs(s,level=1))))
   for seed,t in v.groupby(level=0):checks.append(dict(q,seed=seed,mean=float(t.mean()),**win(t),err=err))
 if file:
  write('ph_2x2x2_factorial.csv',rows);write('f5/by_source.csv',detail);write('f5/leave_one_out.csv',leaves);write('f5/by_seed.csv',checks)
 return rows
if __name__=='__main__':
 old=tab(base/'per_plane.csv')
 fresh=tab(new/'per_plane.csv')
 assert len(old)==3960 and len(fresh)==1320
 prev=tab(base/'pair_hashes.csv')
 newkeys=tab(new/'pair_hashes.csv')
 assert len(prev)==495 and len(newkeys)==165
 for i in newkeys:
  a=[t for t in prev if t['case']==i['case'] and t['z']==i['z'] and t['model'][-2:]==i['model'][-2:]]
  assert len(a)==3 and all(i[f]==r[f] for r in a for f in ('center_sha','CNN_REAL','CNN_REPEAT','VFM_REAL','VFM_REPEAT','native','source'))
  assert all(sha(new/i['model']/(i['case']+'_'+i['z']+'_'+s+'.npy'))==i[s] for s in ('REAL','REPEAT'))
 rows=compute(old+fresh,True)
 for r in rows:
  if r['policy']=='native':print(r['decoder'],r['metric'],*(round(r[k],6) for k in ['mean','std','positive','loo_min','loo_max']))

