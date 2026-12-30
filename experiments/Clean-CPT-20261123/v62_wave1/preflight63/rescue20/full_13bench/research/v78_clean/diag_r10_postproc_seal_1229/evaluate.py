from features import pancakes,tpmap
from prepare import *
import prepare as R
from statistics import mean
assert read(X/'FEATURE_OK')['hash']==sha(X/'feature_audit_ib.csv')
assert not (X/'ALL_DONE').exists()
C={'C2a':.75,'C2b':.80,'C2c':.85}
rules=['C1',*C,'C3','C4']
variants=['V0','B1','B3','V15']+rules
results={};checks=[];dropped=[];sums={};grp={}
src=sorted({k.split('_')[0] for k in V})
assert len(src)==8 and len(V)==11
fields=['PQ3D','mSA','Dice','Stem_PQ3D','Stem_small_recall','bgFP','Merge','Split','TP','FP','FN','Stem_smallTP','single_removed','shared']
def calculate(m,k,combo=None):
 t=rd(m,k);R.K=t['K'];g=t['graph'];f=t['features'];s=f['size']
 assert (m,k)==(t['model'],t['case'])
 old=prev(m,k);base=tpmap(g,s>0)
 small=s<R.K
 thin=pancakes(t)
 conf={i:small&(f['bsum']<p*s) for i,p in C.items()}
 lost={}
 if combo is None:
  lost=dict(B1=s<0,B3=conf['C2a']&(f['dmax']<.35),C1=thin,**conf,C3=small&((f['bsum']<.80*s)|(f['dmax']<.35)))
 else:
  lost={'C4':thin|conf[combo]}
 for v in (list(lost)+(['V0','V15'] if combo is None else [])):
  if v in ('V0','V15'):
   r=old[v];rm=None;single=None
  else:
   take=(s>0)&~lost[v]
   r=stats(g,take,v,*t['sm'])
   if v in ('B1','B3'):exact(r,old[v])
   rm=sum(int(lost[v][j]) for j in g.pred)
   single=sum(int(lost[v][j] and thin[j]) for j in g.pred)
   assert r['TP']+r['FP']+rm==len(g.pred)
   if k=='me2-stem_val01':
    now=tpmap(g,take)
    sm={i for i,n in g.gt.items() if n<R.K}
    assert len(sm)==678 and len(sm&now.keys())==r['smallTP']
    dropped.append(dict(model=m,variant=v,compared_to='B1',lost=len((base.keys()-now.keys())&sm),gained=len((now.keys()-base.keys())&sm),lost_IDs='|'.join(map(str,sorted((base.keys()-now.keys())&sm))),gained_IDs='|'.join(map(str,sorted((now.keys()-base.keys())&sm)))))
  stem=k=='me2-stem_val01'
  x=dict(model=m,case=k,source=k.split('_')[0],variant=v,PQ3D=r['PQ'],mSA=r['mSA'],Dice=r['Dice'],Stem_PQ3D=r['PQ'] if stem else None,Stem_small_recall=r['small'] if stem else None,
   bgFP=r['bgFP'],Merge=r['merge'],Split=r['split'],TP=r['TP'],FP=r['FP'],FN=r['FN'],Stem_smallTP=r['smallTP'] if stem else None,shared=r['shared'],removed=rm,single_removed=single)
  assert (m,k,v) not in results
  results[m,k,v]=x
 if combo is None:
  checks.append(dict(model=m,case=k,K=R.K,B1_pred_sha=t['predsha'],marker_sha=t['marker'],B1='PASS',B3='PASS',V15='PASS',V0='PASS',seconds=t['seconds'],GiB=t['GiB']))
def aggregate(v):
 for m in models:
  z=[results[m,k,v] for k in V]
  a=dict(model=m,level='seed',variant=v,cases=11,sources=8)
  for f in fields:
   if f in ('PQ3D','mSA','Dice','shared'):
    a[f]=mean(mean(t[f] for t in z if t['source']==q) for q in src)
    assert abs(a[f]-sum(t[f]*(.25 if t['source']=='me2-pyra' else 1) for t in z)/8)<1e-12
   elif f.startswith('Stem'):a[f]=z[-1][f]
   else:a[f]=sum(t[f] for t in z) if z[0][f]!=None else None
  assert a['TP']+a['FN']==3347 and a['Stem_smallTP']/678==a['Stem_small_recall']
  sums[m,v]=a
 for m in arms:
  a,b=[sums[m+'-'+j,v] for j in ('15','16')]
  grp[m,v]=dict(model=m,level='two_seed_mean',variant=v,cases=11,sources=8,**{f:mean([a[f],b[f]]) if a[f]!=None else None for f in fields})
assert V[-1]=='me2-stem_val01'
for m,k in itertools.product(models,V):calculate(m,k)
for v in variants[:-1]:aggregate(v)
select=[v for v in C if grp['IB',v]['Stem_small_recall']>=.7866]
combo=max(select,key=lambda v:grp['IB',v]['PQ3D']) if select else None
print('C4 selection',select,combo)
if combo:
 for m,k in itertools.product(models,V):calculate(m,k,combo)
 aggregate('C4')
else:
 for seq,level,store in [(arms,'two_seed_mean',grp),(models,'seed',sums)]:
  for m in seq:store[m,'C4']=dict(model=m,level=level,variant='C4',reason='No eligible C2')
 for m,k in itertools.product(models,V):
  results[m,k,'C4']=dict(model=m,case=k,variant='C4',reason='No eligible C2')
assert len(results)==1100 and len(grp)==50 and len(sums)==100 and len(checks)==110
mapping=dict(PQ='PQ3D',mSA='mSA',Dice='Dice',shared='shared',stemPQ='Stem_PQ3D',stemSmall='Stem_small_recall',merge='Merge',split='Split',bgFP='bgFP',TP='TP',FP='FP',FN='FN')
verified=set()
for row in csv.DictReader((P/'paired_summary.csv').open()):
 key=row['arm'],row['variant']
 if key[1] not in variants[:4]:continue
 assert key not in verified
 verified.add(key)
 for j,f in mapping.items():
  assert abs(float(row[j])-grp[key][f])<1e-12,(key,j,row[j],grp[key][f])
assert len(verified)==20
def ib(v):return grp['IB',v]
gates=[]
for v in rules:
 q=ib(v)
 if 'reason' in q:
  gates.append(dict(variant=v,decision='NA',reason=q['reason']));continue
 n=sum(grp[a,v]['PQ3D']>grp[a,'B1']['PQ3D'] for a in arms)
 alt=sum(grp[a,v]['PQ3D']>grp[a,'V0']['PQ3D'] for a in arms)
 delta=q['PQ3D']-ib('B3')['PQ3D']
 loss=ib('V0')['Stem_small_recall']-q['Stem_small_recall']
 a=n==5;b=delta>=.005
 c=q['Stem_small_recall']>=.7866 and loss<=.015 and q['Stem_PQ3D']>=.5482
 pf=lambda val:'PASS' if val else 'FAIL'
 gates.append(dict(variant=v,wins_B1=n,wins_V0=alt,dPQ_vs_B3_pp=100*delta,Stem_loss_pp=loss*100,Stem_recall=q['Stem_small_recall'],Stem_PQ=q['Stem_PQ3D'],G1=pf(a),G2=pf(b),G3=pf(c),decision=pf(a and b and c),combo=combo if v=='C4' else ''))
for name,data in [('anchors',checks),('gates',gates),('stem_changes',dropped),('seal_summary',list(sums.values())+list(grp.values())),('seal_by_volume',list(results.values()))]:
 table(X/(name+'.csv'),data)
print('anchor tests passed',len(verified),len(checks))
print('PASS rules',[r['variant'] for r in gates if r['decision']=='PASS'])
print('scoring complete',time.ctime())
