from agg import *
ds=allrows()
test={(r['model'],r['case'],r['view']):r for r in tab(A/'ext_error_decomposition.csv')}
assert len(test)==576
for i,r in test.items():
 z=ds[i]
 for c in ['PQ','mSA','Dice','TP','FP','FN','smallTP','smallN','shared_rate','merge_FN','split_FN','split_rate','bgFP','overlapping_FP']:
  assert abs(z[c]-float(r[c]))<1e-8,(i,c)
 assert z['integer_check']=='PASS'
print('R14 full recount ok')
rr=build(ds);ef=effects(rr,ds)
for r in tab(A/'ext_native_comparison.csv'):
 m=r['model']
 if m not in native:continue
 d='MB-1-3D6' if 'MB' in r['dataset'] else 'ME2-10'
 s=next(v for v in rr if v['dataset']==d and v['model']==m)
 for c in main:assert abs(s[c]-float(r[c+'_mean']))<1e-8,(d,m,c)
print('native references ok')
write(J/'r14_recount_receipt.csv',[{k:v.get(k) for k in ['model','case','view','PQ','mSA','Dice','TP','FP','FN','smallTP','smallN','merge_FN','split_FN','integer_check']+sa} for t,v in ds.items() if t in test])
write(J/'r14_effects.csv',[v for v in ef if v['dataset'] in ('MB-1-3D6','ME2-10')])
if len([r for r in ds if r[1] in ids])==2800:
 write(E/'per_image.csv',[r for (m,k,v),r in ds.items() if k in ids])
 write(E/'per_seed.csv',[z for z in rr if z['dataset']=='TEM-100'])
 write(E/'summary.csv',[z for z in pool(rr) if z['dataset']=='TEM-100'])
 print('TEM full recount ok')
