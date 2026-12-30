from pathlib import Path
import numpy as np,pandas as pd,json,os,sys,hashlib
A=Path(__file__).resolve().parent
P=Path(os.environ.get('preD',A))
def export(d,n):
 fn=A/(n+'.csv')
 d.to_csv(fn.with_suffix('.stage'),index=False)
 fn.with_suffix('.stage').replace(fn)
def files(pat):return sorted(A.glob(pat))
def src(x):
 x=x.copy();x['source']=x.case.str.split('_').str[0];return x
geom=src(pd.concat([pd.read_csv(f) for f in files('me2-*.geom.csv')]))
d1=src(pd.concat([pd.read_csv(f) for f in files('me2-*.d1.csv')]))
pair=src(pd.concat([pd.read_csv(f) for f in sorted(P.glob('1?_me2-*_val0?.csv'))]))
assert len(pair)==3347*3*3*3 and not pair.duplicated(['seed','arm','case','gt','view']).any()
assert len(geom)==3347 and geom.small.sum()==894 and geom.complete.sum()==1914
assert len(d1)==832
v=pair[pair.view=='V0'].copy()
d1=d1.merge(geom[['case','gt','complete','n20','n25','n30','kept25']],on=['case','gt'],validate='many_to_one')
assert len(d1)==len(v[(v.arm=='IB')&(v.bulk==1)])
export(d1,'d1_gt_stages')
export(geom,'d2_gt')
def mac(q,columns):return q.groupby(['source','case'])[columns].mean().groupby('source').mean().mean()
rows=[]
for seed,g in list(d1.groupby('seed'))+[('pooled',d1)]:
 for category,z in [('all',g)]+list(g.groupby('source')):
  rec=dict(task='D1',seed=seed,subset=category,N=len(z),GTs=z[['case','gt']].drop_duplicates().shape[0],natural_multi=int((z.n25>=2).sum()))
  for c in ['GT','B','BC','BCD','filtered','nmarker','D']:rec['multi_'+c]=(z[c]>=2).sum()
  for c in ['B','BC','BCD','filtered','none']:rec['first_'+c]=(z['first']==c).sum()
  for c in ['B','BC','BCD','no_pair']:rec['path_'+c]=(z['path']==c).sum()
  assert sum(rec['first_'+i] for i in ['B','BC','BCD','filtered','none'])==len(z)
  rows.append(rec)
geom['long']=geom.LS.ge(geom.LS.quantile(.75))
geom['large']=geom.vol.ge(geom.vol.quantile(.75))
for name,g in [('all',geom),('complete',geom[geom.complete==1]),('elongated_Q4',geom[geom.long]),('volume_Q4',geom[geom.large]),('branched_proxy',geom[geom.branch==1]),('small',geom[geom.small==1])]+list(geom.groupby('source')):
 for t in [20,25,30]:
  q=g.assign(multi=g['n'+str(t)].ge(2),kept=g['kept'+str(t)].ge(2))
  rows.append(dict(task='D2',subset=name,t=t/100,N=len(q),raw_multi=q.multi.sum(),after20=q.kept.sum(),multi_rate=q.multi.mean(),kept_rate=q.kept.mean(),source_macro=mac(q,['multi']).multi))
def freq(z):
 return dict(N=len(z),z0=(z.nmarker==0).sum(),z1=(z.nmarker==1).sum(),z2=(z.nmarker==2).sum(),z3plus=(z.nmarker>=3).sum(),multi_rate=z.multi.mean(),bulk_rate=z.bulk.mean(),source_macro=mac(z,['multi']).multi,bulk_macro=mac(z,['bulk']).bulk)
v['multi']=(v.nmarker>1).astype(int)
for (m,s),g in v.groupby(['arm','seed']):
 for name,z in [('all',g)]+list(g.groupby('source')):rows.append(dict(task='D3',model=m,seed=s,subset=name,**freq(z)))
indices=['seed','case','gt']
t=v.loc[v.arm=='H',indices+['source','multi','bulk','tp']].copy()
for m in ['HN','IB']:
 t=t.merge(v.loc[v.arm==m,indices+['multi','bulk','tp','reason','nmarker']],on=indices,validate='one_to_one',suffixes=('',m))
export(t,'d3_paired')
rr=pd.DataFrame([json.loads(f.read_text()) for f in files('*.result')])
rr=src(rr)
assert not rr.duplicated(['model','case','view','t']).any()
rr['arm']=rr.model.str.split('-').str[0];rr['seed']=rr.model.str[-2:].astype(int)
export(rr,'per_case')
o=rr[rr.t=='oracle'].merge(rr[(rr.t==.25)&(rr.arm=='IB')],on=['case','view','model','arm','seed','source'],suffixes=('_oracle',''),validate='one_to_one')
for metric in ['PQ','mSA','TP','FP','FN']:o['delta_'+metric]=o[metric+'_oracle']-o[metric]
export(o,'d4_by_case')
for (m,view),g in o.groupby(['model','view']):
 if len(g)!=11:continue
 for name,z in [('all',g)]+list(g.groupby('source')):
  metrics=mac(z,['PQ','PQ_oracle','mSA','mSA_oracle','delta_PQ','delta_mSA']).to_dict()
  rows.append(dict(task='D4',model=m,seed=m[-2:],view=view,subset=name,N=len(z),merged_markers=z.merged_oracle.sum(),affected=z.affected_oracle.sum(),**metrics))
export(pd.DataFrame(rows),'d1_d4_summary')
curves=[]
for (m,t),g in rr[(rr.view=='V0')&(rr.t!='oracle')].groupby(['model','t']):
 if len(g)!=11:continue
 q=mac(g,['PQ','mSA','shared'])
 r=g[g.source=='me2-stem'].iloc[0]
 assert r.smallN==678 and g.GT.sum()==3347
 curves.append(dict(arm=m.split('-')[0],seed=m[-2:],t_D=t,PQ=q.PQ,mSA=q.mSA,shared=q.shared,StemRecall=r.smallTP/678,bgFP=g.bgFP.sum(),TP=g.TP.sum(),FP=g.FP.sum()))
c=pd.DataFrame(curves)
if len(c):
 for (m,t),g in c.groupby(['arm','t_D']):
  if len(g)==3:curves.append(dict(arm=m,t_D=t,seed='mean',**g.drop(columns=['arm','t_D','seed']).mean().to_dict()))
 export(pd.DataFrame(curves),'d6_td_curve')
print('n',len(rr),len(o),len(c))
print(pd.DataFrame([r for r in rows if r['task']=='D4' and r['subset']=='all']).to_string(index=False))
if len(rr)==429:
 assert len(o)==66 and len(c)==30 and len(curves)==40
 print(pd.DataFrame(curves).query('seed=="mean"').to_string(index=False))

