from core import *
import numpy as np
src=Path('ana.py').read_text().split("if __name__")[0]
src=src[:src.index(' x=D/')] + """ k=m+'_'+c
 ar=np.load(k+'.ids.npz')
 r=ar['z' if v=='V0' else 'z1']
 z={int(j):int(r[j]) for j in np.flatnonzero(r)}
 ids=set(z)
 assert len(ids)==s['pred'] and set(p)<=ids
 """+src[src.index('if z is not None:'):]
src=src[:src.index('  p3={}')]+"""  af,sf=json.loads((D/(m+'_'+c+'.iface')).read_text())
  af=[w for w in af if w['j'] in ids]
  sf=[w for w in sf if w['view']==v and w['pure']]
  active=[w for w in af if w['shared']]
  b['candidatePairs']=len(set((w['i'],w['l']) for w in af))
  b['shareConfirmed']=len({h for w in active for h in (w['i'],w['l']) if h not in t})
  b['shared_pairs']=len(set((w['i'],w['l']) for w in active))
  for label in ['XY','Z','both','noncontact']:
   b[label]=len(set((w['i'],w['l']) for w in active if w['direction']==label))
   b['all_'+label]=len(set((w['i'],w['l']) for w in af if w['direction']==label))
  assert sum(b[label] for label in ['XY','Z','both','noncontact'])==b['shared_pairs']
  for axis in ['XY','Z','tie']:b['break'+axis]=sum(w['axis']==axis for w in sf)
  b['breakGap']=sum(w['route']=='gap' for w in sf)
  assert len(sf)==b['split']
  for tag in ('edge','core','break'):
   h=sf if tag=='break' else [w for w in active if w.get('edgeN')]
   b[tag+'Units']=len(h)
   for f in ['B','C','D','pass','Dhigh','Clow']+[l+str(r) for l in 'BCD' for r in [10,25,50,75,90]]:
    b[tag+f]=mean(w[tag+f] for w in h) if h else None
  for name,labels in [('O1',{'XY','both'}),('O2',{'Z'}),('O3',{'XY','both','Z','noncontact'})]:
   parts=defaultdict(set)
   for w in active:
    if w['direction'] in labels:parts[w['j']].update([w['i'],w['l']])
   p3={};z3={};new=max(ids,default=0)
   for j,q in p.items():
    if j not in parts:p3[j]=q;z3[j]=z[j];continue
    part=parts[j];anchor=top({i:q[i] for i in part})
    left=part-{anchor}
    p3[j]={i:h for i,h in q.items() if i not in left}
    z3[j]=z[j]-sum(q[i] for i in left)
    for i in left:
     new+=1;p3[new]={i:q[i]};z3[new]=q[i]
   assert sum(z3.values())==sum(z[j] for j in p)
   o[name]=2*match(g,p3,n,z3)[1]/(len(n)+s['bgFP']+len(p3))
   o[name+'_blocks']=len(parts)
   o[name+'_added']=len(p3)-len(p)
"""+src[src.index(" o['sizes_verified']"):]
exec(src)
def summarize(data):
 a,b,o=[[x[i] for x in data] for i in range(3)]
 for x in a:
  assert x['pred']==sum(x[k] for k in ['TP','bgTiny','bgLarge','splitTiny','splitLarge','merge','low'])
 for data in (a,b,o):
  rr=[]
  for m,v in itertools.product(M,['V0','V15']):
   d=[x for x in data if x['model']==m and x['view']==v]
   if not d:continue
   for case in list(sorted(set(x['case'].split('_')[0] for x in d)))+['macro8','pooled']:
    u=[x for x in d if x['case'].split('_')[0]==case] if case.startswith('me2') else d
    t=dict(model=m,case=case,view=v)
    for k in u[0]:
     if k in t:continue
     if case=='pooled':
      t[k]=sum(x[k] for x in u) if k in 'GT TP FP FN pred bgFP split merge low miss shareConfirmed share noSeed shared_pairs XY Z both noncontact breakXY breakZ breakGap breaktie edgeUnits missNoSeed overlapNoSeed'.split() else None
     else:t[k]=macro(u,k)
    rr.append(t)
  data.extend(rr)
 x={(i['model'],i['case'],i['view']):i for i in a}
 for seed,v in itertools.product(('15','16'),['V0','V15']):
  rows=[]
  for c in V:
   l=x['H-'+seed,c,v];r=x['HM-'+seed,c,v]
   t=dict(model='HM-H-'+seed,case=c,view=v)
   for f in l:
    if f not in t:t[f]=r[f]-l[f]
   den=(l['GT']+l['pred']+r['GT']+r['pred'])/2
   cols=['TP','bgTiny','bgLarge','splitTiny','splitLarge','merge','low']
   for f in cols:t[f+'_pp']=-50*(l['PQ']+r['PQ'])*t[f]/den
   t['IoU_sum_pp']=100*((r['GT']+r['pred'])*r['PQ']-(l['GT']+l['pred'])*l['PQ'])/den
   assert abs(t['IoU_sum_pp']+sum(t[f+'_pp'] for f in cols)-100*t['PQ'])<1e-9
   rows.append(t)
  a+=rows+[dict(model='HM-H-'+seed,case='macro8',view=v,**{f:macro(rows,f) for f in rows[0] if f not in ('model','case','view')})]
 return a,b,o
if __name__=='__main__':
 with ProcessPoolExecutor(6) as pool:r=list(pool.map(one,itertools.product(M,V,['V0','V15'])))
 for f,t in zip(('hm_vs_h_v0_v15_breakdown','fn_geometry_anatomy','oracle_counterfactual_pq'),summarize(r)):write(f+'.csv',t)

