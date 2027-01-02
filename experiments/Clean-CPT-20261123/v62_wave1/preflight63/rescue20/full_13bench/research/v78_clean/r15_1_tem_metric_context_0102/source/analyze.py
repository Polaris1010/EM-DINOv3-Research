from core import *
from statistics import mean,stdev
from collections import defaultdict,Counter
import numpy as np,math
P=Path('f5')
a=tab(P/'per_plane.csv'); assert len(a)==3960
def by(a,*keys):
 b=defaultdict(list)
 for r in a:b[tuple(r[k] for k in keys)].append(r)
 return b
def ok(x):return x not in (None,'','None')
fields=['PQ','mSA','Dice','IoU','F1_50','F1_75','TP','FP','FN','bgFP','shared','no_seed','Dpeak','merge','split_rate','split_count','B_MAE','C_MAE','D_MAE']
def summarize(a,keys):
 out=[]
 for k,g in by(a,*keys).items():
  q=dict(zip(keys,k));q['n']=len(g)
  for f in fields:
   v=[float(x[f]) for x in g if ok(x[f])]
   q[f]=mean(v) if len(v)==len(g) else None
  out.append(q)
 return out
orig=a
missing={(x['case'],x['z']) for x in a if not x['PQ']}
write(P/'coverage.csv',[dict(case=k,z=z,common=(k,z) not in missing,views=len(g),double_empty=sum(not x['PQ'] for x in g),gt=g[0]['GT']) for (k,z),g in by(a,'case','z').items()])
assert all(not x['PQ'] or float(x['PQ'])>=0 for x in a)
a=[x for x in a if (x['case'],x['z']) not in missing]
print('double empty any view',missing,len(a))
nc={k:len(set(x['z'] for x in g)) for (k,),g in by(a,'case').items()}
assert len(nc)==11
keys=['GTpolicy','arm','seed','view','context']
b=summarize(a,keys+['source','case']);c=summarize(b,keys+['source']);d=summarize(c,keys)
assert len(b)==792 and len(c)==576 and len(d)==72
write(P/'per_source.csv',c);write(P/'per_case.csv',b);write(P/'per_seed.csv',d)
out=[]
for k,g in by(d,'GTpolicy','arm','view','context').items():
 q=dict(zip(['GTpolicy','arm','view','context'],k))
 for f in fields:
  x=[r[f] for r in g]
  if all(ok(t) for t in x):q.update({f:mean(x),f+'_sd':stdev(x)})
 out.append(q)
write(P/'summary.csv',out)
vv=['R0-2D-V0','R7-2D-V0'];arms=['H','PIB','IB'];eff=[];drop=[];brk=[]
def effects(g):
 def v(m,r,t):return next(float(x['PQ']) for x in g if x['arm']==m and x['view']==r and x['context']==t)
 def dd(m,r):return v(m,r,'REPEAT')-v(m,r,'REAL')
 for r in vv:
  e={'Delta_'+m:dd(m,r) for m in arms}
  e.update({'CPT_'+t:v('IB',r,t)-v('PIB',r,t) for t in ('REAL','REPEAT')})
  e['I_context']=e['CPT_REPEAT']-e['CPT_REAL']
  assert abs(e['I_context']-dd('IB',r)+dd('PIB',r))<1e-10
  e['I_IB']=dd('IB',r)-dd('H',r)
  if r==vv[-1]:e['I_decode']=dd('IB',r)-dd('IB',vv[0])
  for f,x in e.items():yield r,f,100*x
for (pol,seed,case,z),rows in by(a,'GTpolicy','seed','case','z').items():
 assert len(rows)==12
 for r,f,x in effects(rows):
  brk.append(dict(GTpolicy=pol,seed=seed,case=case,z=z,source=rows[0]['source'],view=r,metric=f,pp=x))
write(P/'plane_effects.csv',brk)
sr=[]
for (pol,seed,source),rows in by(c,'GTpolicy','seed','source').items():
 for r,f,x in effects(rows):
  sr.append(dict(GTpolicy=pol,seed=seed,source=source,view=r,metric=f,pp=x))
write(P/'source_effects.csv',sr)
for (pol,r,f),g in by(sr,'GTpolicy','view','metric').items():
 for seed in ['15','16','17','mean']:
  vals={s:mean(v['pp'] for v in rows if seed=='mean' or v['seed']==seed) for (s,),rows in by(g,'source').items()}
  assert len(vals)==8
  lo={s:mean(y for k,y in vals.items() if k!=s) for s in vals}
  q=dict(GTpolicy=pol,view=r,metric=f,seed=seed)
  for s,v in lo.items():drop.append(dict(q,omit=s,pp=v))
  std=stdev(mean(x['pp'] for x in g if x['seed']==j) for j in ['15','16','17']) if seed=='mean' else None
  eff.append(dict(q,pp=mean(vals.values()),sd=std,positive=sum(v>1e-8 for v in vals.values()),negative=sum(v< -1e-8 for v in vals.values()),tie=sum(abs(v)<=1e-8 for v in vals.values()),low=min(lo.values()),high=max(lo.values()),n=8))
write(P/'effects.csv',eff);write(P/'leave_one_out.csv',drop)
# Independent direct plane weights
for x in d:
 g=[row for row in a if all(row[k]==x[k] for k in keys)]
 assert len(g)==55-len(missing)
 w=sum(float(row['PQ'])/(nc[row['case']]*(32 if row['source']=='pyra' else 8)) for row in g)
 assert abs(w-x['PQ'])<1e-10
for x in eff:
 g=[row for row in brk if row['metric']==x['metric'] and row['view']==x['view'] and row['GTpolicy']==x['GTpolicy'] and x['seed'] in ('mean',row['seed'])]
 w=sum(row['pp']/(nc[row['case']]*(32 if row['source']=='pyra' else 8)) for row in g)/(3 if x['seed']=='mean' else 1)
 assert abs(w-x['pp'])<1e-8
print('independent OK')
for q in out:
 if q['GTpolicy']=='native':print(q['arm'],q['view'],q['context'],round(q['PQ'],6),round(q['PQ_sd'],6))
for q in eff:
 if q['seed']=='mean' and q['view']==vv[1]:print(q['GTpolicy'],q['metric'],*[round(q[k],4) for k in ('pp','sd','low','high')],q['positive'])
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True,layout='constrained')
for ax,v in zip(axes,vv):
 x=sorted(set(i['source'] for i in sr))
 for j,(f,label,color) in enumerate(zip(['Delta_H','Delta_PIB','Delta_IB','I_context'],['H','PIB','IB','Context interaction'],['#6c7381','#b86119','#00588f','#008978'])):
  y=[mean(t['pp'] for t in sr if t['source']==s and t['metric']==f and t['GTpolicy']=='native' and t['view']==v) for s in x]
  ax.scatter(y,np.arange(8)+(j-1.5)*.17,label=label,c=color,s=24)
 ax.axvline(0,color='#8899aa',lw=1);ax.set_yticks(range(8),[s.title() for s in x]);ax.grid(axis='y',alpha=.17);ax.set_title(v);ax.set_xlabel('PQ change (pp)');ax.spines[['right','top']].set_visible(False)
axes[1].legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False);fig.suptitle('Repeated center minus real context  |  Three downstream seeds')
for ext in ['pdf','png','svg']:fig.savefig(P/('context.'+ext),dpi=320)

