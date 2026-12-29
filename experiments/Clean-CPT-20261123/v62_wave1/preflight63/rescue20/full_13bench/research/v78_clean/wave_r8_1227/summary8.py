from base8 import *
from plan import timewait
L=Y/'validation'
orig=['origN','origP','orig15','orig16']
allm=orig+jobs
what='PQ mSA Dice IoU recall shared zero small isolated contactShared multi FP TP FN bgFP pred GT merge split miss strongMerge clusters FPmatched FPunmatched contactFN isolatedFN pq_no_bg deletedTP deletedFP SQ RQ sec gpu_sec peak'.split()
def macro(rows,scheme):
 t={}
 for f in what:
  g=defaultdict(list)
  for x in rows:
   if x[f]!=None:g[x['case'] if scheme==11 else x['source']].append(x[f])
  t[f]=np.mean([np.mean(v) for v in g.values()]) if g else None
  if len(g)!=scheme:t[f+'N']=len(g)
 return t
def finish():
 dat=[r for m in allm for k in V for r in read(scorefile(m,k))]
 assert len(dat)==242 and len(set((x['case'],x['model'],x['volume']) for x in dat))==242
 for x in dat:
  assert x['TP']+x['FN']==x['GT'] and x['FP']==x['FPmatched']+x['FPunmatched']+x['bgFP']
  assert abs(x['referencePQ']-x['PQ'])<1e-6
 table(L/'per_case.csv',[x for x in dat if x['model'] in jobs])
 table(L/'aligned_history.csv',[x for x in dat if x['model'] in orig])
 table(L/'merge_split_analysis.csv',[{k:x[k] for k in 'model case volume GT shared zero multi merge strongMerge clusters split miss FPmatched FPunmatched bgFP deletedTP deletedFP small'.split()} for x in dat])
 pairs=[]
 for vol in ('V0','V15'):
  srcs=sorted(set(x['source'] for x in dat))
  assert len(srcs)==8
  sg={(m,s):macro([x for x in dat if x['volume']==vol and x['model']==m and x['source']==s],8) for s in srcs for m in allm}
  for group,pos,neg in [('CPT15',['C4-15'],['P4-15']),('CPT16',['C4-16'],['P4-16']),('CPTmean',jobs[:2],jobs[2:4]),
   ('interaction15',['C4-15','origP'],['P4-15','orig15']),('Mask',['M4-15'],['C4-15']),('tau3',['C3-15'],['C4-15']),('half',['H-15'],['C4-15']),('fix15',['C4-15'],['orig15']),('fix16',['C4-16'],['orig16'])]:
   for f in ['PQ','Dice','shared','FP','mSA','recall','split']:
    dif={s:(sum(sg[m,s][f] for m in pos)-sum(sg[m,s][f] for m in neg))/(len(pos) if group!='interaction15' else 1) for s in srcs}
    for s,t in dif.items():
     vals=np.array(list(dif.values()))
     pairs.append(dict(group=group,volume=vol,metric=f,source=s,delta=t,without=(sum(vals)-t)/7,macro8=vals.mean(),win=sum(vals>0),tie=sum(vals==0),loss=sum(vals<0)))
 table(L/'paired_effects.csv',pairs)
 for w in [8,11]:
  rr=[]
  for m in allm:
   for vol in ['V0','V15']:
    xs=[x for x in dat if x['volume']==vol and x['model']==m]
    assert len(xs)==11
    rr.append(dict(model=m,volume=vol,n=11,**macro(xs,w)))
  table(L/f'macro{w}.csv',rr)
  if w==8:
   for x in rr:print(x['model'],x['volume'],*(round(x[k],4) for k in ['PQ','mSA','Dice','recall','shared','bgFP','small','split']))
def fixed():
 rows=[];registry=[]
 for m in jobs:
  for t in [200,2000,6000,10000]:
   r=read(L/f'{m}_{t}.json')
   assert len(r['samples'])==33
   for v in r['samples']:
    for i,l in enumerate(v['stats']):
     x,u,a,z,e,w,f=l[0]
     rows.append(dict(model=m,step=t,case=v['case'],frac=v['frac'],input=v['sha'],stage=i+2,rawL2=a/x,effL2=e/x,raw=z/u,eff=w/u,factor=f))
  for k in V:
   a=read(rel(m,k)/'ready')
   assert a['model']==m and a['case']==k
   registry.append(dict(model=m,case=k,ck=r['hash'],protocol=sha(Y/'protocol.json'),prob=a['sha'],key=a['key'],score=sha(scorefile(m,k))))
 assert len({r['input'] for r in rows})<=33
 table(Y/'training/window_dynamics.csv',rows)
 table(Y/'registry.csv',registry)
if __name__=='__main__':
 while not all(scorefile(m,k).exists() for m in allm for k in V):timewait(90)
 finish()
 fixed()
