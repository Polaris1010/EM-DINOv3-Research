from summary78 import *
rows=[]
for v in views:
 for g in sources:
  ss=[k for k in cases if src(k)==g]
  means={m:st.mean(data[m,k,v]['PQ'] for k in ss) for m in models}
  dd={m:st.mean(data['C9',k,v][m]-data['R11',k,v][m] for k in ss) for m in ('TP','FP','FN','split','merge','miss','mSA')}
  rec=dict(view=v,source=g,n=len(ss),**means,C9_R11_pp=100*(means['C9']-means['R11']),**{'delta_'+k:x for k,x in dd.items()})
  rows.append(rec)
  print(g,v,*[round(x,4)for x in (means['R01'],means['R11'],means['C9'],rec['C9_R11_pp'])],dd['TP'],dd['FP'])
write('paired_by_source.csv',rows)
for m in models:
 t=[q for q in a.values() if q['model']==models[m] and q['view']=='V15']
 print(m,'zeros',sum(int(q['seed_raw'])==0 for q in t),'minD',min(float(q['D_cand_median'])for q in t))
z=list(csv.DictReader(open(w/'phase.csv')))
stats=[]
for dx in ('0','8'):
 for level in ('lt2','ge2'):
  for mode in ('AAAA','ABAB','ABBA','BAAB'):
   q=[t for t in z if t['pattern']==mode and t['dx']==dx and (float(t['anisotropy'])>=2)==(level=='ge2')]
   stats.append(dict(dx=dx,dy=q[0]['dy'],anisotropy=level,pattern=mode,windows=len(q),cases=len(set(t['case'] for t in q)),min_z_nm=min(float(t['z_span_nm']) for t in q),max_z_nm=max(float(t['z_span_nm']) for t in q),energy=st.median(float(t['signal_energy']) for t in q),ratio=st.median(float(t['contamination_ratio']) for t in q)))
write('phase_strata.csv',stats)
print('windows',len(z)//8,len(set(t['case'] for t in z)))
