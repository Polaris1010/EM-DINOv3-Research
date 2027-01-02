from core import *
from collections import defaultdict
from statistics import mean,stdev
import math
log('F4','start','Recompute from case rows, detect rounding and weighting changes','Unreported denominators, seed duplication or cross-dimensional pooling',[R/'metrics/per_case.csv',R/'tem/per_image.csv',R/'metrics/summary.csv'])
t=tab(R/'tem/per_image.csv');s=tab(R/'metrics/per_case.csv')
m={a['case_id']:a['dataset'] for a in tab(R/'audit/release.csv') if a['split']=='test'}
idx={(a['model'],a['case'],a['view']):a for a in s+t}
mb={a['case'] for a in s if a['dataset']=='MB-1-3D6'}
assert len(m)==11 and len(mb)==6
# compare against R14 primary and diagnostic inputs
r14=tab(B/'r14_ext_r7_v0_1231/ext_error_decomposition.csv')
for r in r14:
 x=idx[r['model'],r['case'],r['view']]
 for f in ['PQ','mSA','Dice','TP','FP','FN','smallTP','smallN','shared_rate','split_rate','merge_FN','split_FN','bgFP','overlapping_FP']:assert abs(float(r[f])-float(x[f]))<=1e-8
assert len(r14)==576
fields='PQ mSA Dice SQ RQ Recall IoU F1_50 F1_75 shared_rate split_rate'.split()+['SA'+str(i) for i in range(50,96,5)]
counts='TP FP FN GT pred merge_FN split_FN mixed_FN bgFP overlapping_FP fragment_FP smallTP smallN small_pred small_predTP split_count'.split()
res=[];diff=[];agg=defaultdict(list);raw={}
for row in tab(R/'metrics/per_seed.csv'):
 d=row['dataset'];v=row['view'];a=row['arm'];j=row['model']
 if d=='MB-1-All7':
  vals={f:(6*raw['MB-1-3D6',j,v][f]+raw['TEM-100',j,v.replace('-V0','-2D-V0')][f])/7 for f in fields[:3]}
 else:
  K=mb if d=='MB-1-3D6' else {x['case'] for x in t} if d=='TEM-100' else {k for k in m if (m[k]=='Pyra')==(d=='Pyra') or d in ['ME2-11','ME2-8']}
  assert len(K)==int(row['target']),(d,K)
  b=[idx.get((j,k,v),{}) for k in K]
  vals={}
  for f in fields+counts:
   if not all(q.get(f) for q in b):continue
   arr=defaultdict(list)
   for k,q in zip(K,b):arr[m[k] if d=='ME2-8' else k].append(float(q[f]))
   vals[f]=sum(int(q[f]) for q in b) if f in counts else mean(mean(l) for l in arr.values())
  if 'smallN' in vals:
   for z,c,n in [('small','smallTP','smallN'),('other','smallTP','smallN')]:
    for metric,cn,dn in [('recall',c,n),('precision','small_predTP','small_pred')]:
     def pair(q):
      return (int(q[cn]),int(q[dn])) if z=='small' else (int(q['TP'])-int(q[cn]),int(q['GT' if metric=='recall' else 'pred'])-int(q[dn]))
     x,y=pair(vals);key=z+'_'+metric
     if y:vals[key+'_pool']=x/y
     rates=[x/y for x,y in map(pair,b) if y]
     if rates:vals[key+'_macro']=mean(rates)
     vals[key+'_n']=len(rates)
 raw[d,j,v]=vals
 for f,x in vals.items():
  if row.get(f):
   e=x-float(row[f])
   if abs(e)>1e-8:diff.append((d,j,v,f,e))
 agg[d,a,v].append(vals)
 res.append(dict(dataset=d,model=j,view=v,**vals))
for (d,j,v),q in raw.items():
 if d=='ME2-11' and 'PQ' in q:
  for f in fields[:3]:assert abs(q[f]-(10*raw['ME2-10',j,v][f]+raw['Pyra',j,v][f])/11)<1e-8
write('f4/per_seed.csv',res)
summary={};comp=[]
for r in tab(R/'metrics/summary.csv'):
 d,a,v=key=r['dataset'],r['arm'],r['view'];b=agg[key];s={}
 for f in set.intersection(*(set(x) for x in b)):
  z=[x[f] for x in b];s[f]=mean(z)
  if len(z)>1:s[f+'_sd']=stdev(z)
 for f,x in s.items():
  if r.get(f):
   e=x-float(r[f]);comp.append(dict(dataset=d,method=a,view=v,metric=f,original=r[f],recomputed=x,error=e,verdict='MATCH' if abs(e)<=1e-8 else 'MISMATCH'))
   if abs(e)>1e-8:diff.append((*key,f,e))
 summary[key]=s
write('f4/r15_recomputed.csv',comp)
rr=[]
for fil in ['table1','table1b','table1c']:
 for r in tab(R/'paper'/(fil+'.csv')):
  for col,val in r.items():
   if ' ' not in col:continue
   d,f=col.split();a=r['Method'];v='native' if a not in ['IB','ZIB'] else 'R7-2D-V0' if d=='TEM-100' else 'R7-V0'
   s=summary[d,a,v];x=s.get(f)
   ok=(x==None and val=='NA') or (x!=None and abs(x-float(val.split()[0]))<=.00005 and ('±' not in val or abs(s[f+'_sd']-float(val.split()[-1]))<=.00005))
   rr.append(dict(table=fil,method=a,item=col,value=val,recomputed=x,verdict='MATCH' if ok else 'MISMATCH'))
for r in tab(R/'paper/fig2_event_stats.csv'):
 for i in [15,16,17]:
  q=lambda v:float(idx['IB-'+str(i),r['case'],v][r['stat']])
  x=q('R7-V0')-q('R0-V0');v=float(r['seed'+str(i)])
  rr.append(dict(table='fig2',method='IB-'+str(i),item=r['case']+' '+r['stat'],value=v,recomputed=x,verdict='MATCH' if abs(x-v)<1e-8 else 'MISMATCH'))
write('f4/manuscript_check.csv',rr)
print('diff',diff[:4],len(diff),len(comp),len(rr),[q for q in rr if q['verdict']!='MATCH'][:2])
print('AIS',summary['ME2-8','uSAM2-AIS','native']['PQ'])
for i in (15,16,17):
 a=lambda j,v:raw['TEM-100',j+'-'+str(i),'R'+str(v)+'-2D-V0']['PQ']
 print(i,a('IB',7)-a('PIB',7),a('IB',7)-a('H',7),a('IB',7)-a('IB',0),a('IB',7)-a('IB',0)-a('H',7)+a('H',0))

