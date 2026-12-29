from base8 import *
G=Y/'geometry'
def records(p):return list(csv.DictReader(p.open()))
rows=records(G/'instance_edt.csv')
for k in V:
 for j in range(3):
  vv={int(r['id']):r for r in records(G/f'G{j}{k}.csv')}
  for r in rows:
   if r['case']==k:
    for v in ('raw','kept','shared'):r[f'g{j}{v}']=int(vv[int(r['id'])][v])
table(G/'per_object.csv',rows)
risks=[]
for k in V+['ALL','Pyra4']:
 for b in (1,0,'all'):
  d=[r for r in rows if (k=='ALL' or r['case']==k or (k=='Pyra4' and 'pyra' in r['case'])) and (b=='all' or int(r['complete'])==b)]
  if not d:continue
  for j in range(3):
   pk=[float(r['peak']) for r in d]
   def arr(s):return np.array([int(r[f'g{j}{s}']) for r in d])
   risks.append(dict(case=k,complete=b,g=j,n=len(d),bound=4*min(pk),min=min(pk),q01=np.quantile(pk,.01),q05=np.quantile(pk,.05),q50=np.median(pk),q95=np.quantile(pk,.95),le46945=sum(x<=46.945 for x in pk),Dzero=sum(arr('vox')==0),Dmulti=sum(arr('cc')>1),BCzero=sum(arr('raw')==0),filtered_zero=sum(arr('kept')==0),multi=sum(arr('kept')>1),shared=sum(arr('shared')),recall=np.mean(arr('kept')>0)))
table(G/'zero_seed_risk.csv',risks)
for t in risks:
 if t['g']==1 and t['complete']==1:print(*(t[k] for k in 'case n min le46945 BCzero filtered_zero'.split()))
table(G/'oracle_comparison.csv',[r for k in V for j in range(3) for suffix in ('','bc') if scorefile(f'G{j}'+suffix,k).exists() for r in read(scorefile(f'G{j}'+suffix,k))])
