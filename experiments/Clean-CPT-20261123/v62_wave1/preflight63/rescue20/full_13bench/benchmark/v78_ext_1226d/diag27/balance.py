from pathlib import Path
import csv,json,statistics as st
from collections import Counter
d=Path(__file__).parent
cases=sorted({a['case'] for a in csv.DictReader((d.parent/'volumes.csv').open()) if a['dataset']=='ME2-10'})
out=[];counts=Counter();rows=[];pairs=[]
for k in cases:
 names=[d/(j+'_FG1_10k_'+k+'.json') for j in ['P0','R11']]
 if not all(n.exists() for n in names):continue
 p,c=[{a['gt']:a for a in json.load(n.open())}for n in names]
 assert p.keys()==c.keys()
 lost={i for i in p if p[i]['match15'] and not c[i]['match15']}
 gain={i for i in p if c[i]['match15'] and not p[i]['match15']}
 both={i for i in p if c[i]['match15'] and p[i]['match15']}
 row=dict(case=k,total=len(p),lost=len(lost),gain=len(gain),net=len(lost)-len(gain),both=len(both),neither=len(p)-len(lost|gain|both))
 print(k,*row.values())
 out.append(row)
 for flag,ids,r in [('lost',lost,c),('gain',gain,p),('C_FN',set(p)-both-gain,c),('P_FN',set(p)-both-lost,p)]:
  cnt=Counter(r[i]['category'] for i in ids)
  counts.update({(flag,t):v for t,v in cnt.items()})
  rows.append(dict(case=k,group=flag,n=len(ids),merge_any=sum(bool(r[i]['majority_adjacent']) for i in ids),no_D_seed=sum(r[i]['BC']>0 and r[i]['raw']==0 for i in ids),no_BC=sum(r[i]['BC']==0 for i in ids),high_B_merge=sum(bool(r[i]['majority_adjacent']) and r[i]['B']>=.9*r[i]['vox'] for i in ids),**cnt))
 a=json.load((d/('cos_'+k+'.json')).open())
 for axis in ['XY','Z','all']:
  for group in ['all','lost_join','stable']:
   b=[x for x in a if (axis=='all' or ('XY' if x['axis'] else 'Z')==axis) and (group=='all' or (group=='lost_join' and (x['i'] in lost or x['j'] in lost) and (x['i'] in c[x['j']]['majority_adjacent'] or x['j'] in c[x['i']]['majority_adjacent'])) or (group=='stable' and x['i'] in both and x['j'] in both))]
   if not b:continue
   m=[st.mean(x[t] for x in b) for t in ('p0_cross','c0_cross','p0_within','c0_within')]
   pairs.append(dict(case=k,axis=axis,group=group,n=len(b),pairs=len({(x['i'],x['j']) for x in b}),p0=m[0],c0=m[1],p0self=m[2],c0self=m[3],dcross=m[1]-m[0],dmargin=(m[3]-m[1])-(m[2]-m[0])))
for g in ['lost','gain','P_FN','C_FN']:
 print(g,{k:n for (t,k),n in counts.items() if t==g},*[sum(r[col] for r in rows if r['group']==g)for col in ('n','merge_any','no_D_seed','no_BC','high_B_merge')])
for axis in ['all','XY','Z']:
 for group in ['all','lost_join','stable']:
  b=[p for p in pairs if p['axis']==axis and p['group']==group]
  if b:print(axis,group,len(b),sum(r['n'] for r in b),sum(r['pairs'] for r in b),*[round(st.mean(r[t] for r in b),5) for t in ['p0','c0','p0self','c0self','dcross','dmargin']])
if len(out)==10:
 assert sum(a['net'] for a in out)==485 and sum(a['total'] for a in out)==3516
 for n,a in [('balance',out),('phenotypes',rows),('cosines',pairs)]:
  if (d/(n+'.csv')).exists():continue
  with (d/(n+'.csv')).open('x') as f:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in a for k in r)),restval=0);w.writeheader();w.writerows(a)
