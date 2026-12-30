from pathlib import Path
import pandas as pd,numpy as np,json,os,sys,itertools,hashlib
from scipy.stats import binomtest
A=Path(os.environ['out'])
P=Path(os.environ['preD'])
X=Path(os.environ['x'])
V=sorted(['me2-'+n+'_val01' for n in 'beta jurkat macro mossy podo sperm stem'.split()]+['me2-pyra_val0'+str(i) for i in range(1,5)])
assert os.getenv('CUDA_VISIBLE_DEVICES')==''
def load(n):return pd.read_csv(A/(n+'.csv'),float_precision='round_trip',low_memory=False)
def dump(n,t):t.to_csv(A/(n+'.csv'),index=False)
d=load('per_case')
e=set()
for arm,seed,k in itertools.product(['H','IB'],[15,16,17],V):
 m=arm+'-'+str(seed)
 e.update((m,k,'V0',v) for v in ['0.25','0.3','0.325','0.35','0.4'])
 if arm=='IB':e.update([(m,k,'C2b','0.25'),(m,k,'C2b','oracle'),(m,k,'V0','oracle')])
assert len(d)==len(e)==429
assert set(map(tuple,d[['model','case','view','t']].values))==e
assert d[['GT','smallN','PQ','mSA','TP','FP','FN','bgFP','shared']].notna().all().all()
assert d[['PQ','mSA','shared']].ge(0).all().all() and d[['PQ','mSA','shared']].le(1).all().all()
assert ((d.TP+d.FN)==d.GT).all() and (d.bgFP<=d.FP).all()
assert len(load('d6_td_curve'))==40
assert len(load('d4_by_case'))==66
assert len(load('d2_gt'))==3347
assert len(load('d1_gt_stages'))==832
r=load('d1_d4_summary')
a=r[(r.task=='D4') & (r.subset=='all')]
assert len(a)==6
t=load('d4_by_case')
pairs=['delta_PQ','delta_mSA','PQ','PQ_oracle','mSA','mSA_oracle']
by=t.groupby(['view','seed','source'])[pairs].mean().reset_index()
assert len(by)==48
for _,w in a.iterrows():
 b=by[(by.view==w['view'])&(by.seed==int(w.seed))]
 for c in pairs:assert abs(b[c].mean()-w[c])<1e-10
for _,w in load('d6_td_curve').iterrows():
 b=d[(d['view']=='V0')&(d.arm==w.arm)&(d.t==str(w.t_D))]
 if w.seed!='mean':b=b[b.seed==int(w.seed)]
 assert len(b)==(33 if w.seed=='mean' else 11)
 for c in ['PQ','mSA','shared']:
  assert abs(np.average(b[c],weights=b.source.map(lambda s:.25 if s=='me2-pyra' else 1))-w[c])<1e-10
 assert abs(b[b.source=='me2-stem'].smallTP.mean()/678-w.StemRecall)<1e-10
 assert b.bgFP.sum()/b.seed.nunique()==w.bgFP
f=load('oof')
assert len(f)==526 and f.same.sum()==263 and f.source.nunique()==7 and len(load('query_coverage'))==33
assert not f.duplicated(['case','seed','pair','same']).any()
for probe,model in itertools.product(['D5a','D5b'],['P0','Clean-C0_100k','BCD']):
 assert f[probe+'_'+model].notna().all()
new=load('new_bulk_by_id');z=new[new.view.eq('V0')]
assert len(z)==504 and z.lost.sum()==149 and z.gained.sum()==62
assert (load('d1_gt_stages').path=='BCD').sum()==572
assert set(x.stem for x in A.glob('me2-*.query'))==set(V)
ref=pd.read_csv(X/'internal_3seed_by_volume.csv')
ref=ref[ref.model.str.fullmatch('(H|HN|IB)-1[567]') & ref.case.isin(V)]
assert len(ref)==297
manifest=[]
for (m,k),tt in ref.groupby(['model','case']):
 q=json.loads((P/(m+'_'+k+'.json')).read_text())
 for _,r0 in tt.iterrows():
  for c in ['PQ','TP','FP','FN','split']:assert abs(q['scores'][r0.variant][c]-r0[c])<1e-9
 manifest.append({'model':m,'case':k,'B':q['sha'][0],'C':q['sha'][1],'D':q['sha'][2],'seed':q['marker']})
dump('anchor_hashes',pd.DataFrame(manifest))
stats=by.groupby(['view','source'])[pairs].mean().reset_index()
for c in ['delta_PQ','delta_mSA']:
 stats[c+'_loo']=(stats.groupby('view')[c].transform('sum')-stats[c])/7
dump('d4_sources',stats)
print(stats.round(5).to_string(index=False));print(stats.groupby('view')[pairs].mean())
print('PASS: 99 replay keys, 297 historical views, 330 threshold keys, 33 IB C2b, 66 oracle views, 526 OOF predictions, 832 bulk events.')
