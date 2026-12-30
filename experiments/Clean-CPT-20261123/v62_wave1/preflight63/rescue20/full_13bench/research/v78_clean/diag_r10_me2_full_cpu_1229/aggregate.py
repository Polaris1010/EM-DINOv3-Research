from flow import *
from statistics import fmean
from review import review
anchors='V0 V15 B0 B1 B2 B3 C2b'.split()
variants=paths+anchors
controls='M500:M64 MR500:M500 D500:D64 DR500:D500 D64:M64 D500:M500 DR500:MR500'.split()
refs='B1 B2 B3 V0 V15 C2b'.split()
rates='PQ mSA Dice SQ RQ Recall small shared R_shared'.split()
counts='TP FP FN GT bgFP otherFP merge split smallTP smallN'.split()
extra='Stem_PQ Stem_small small_pool'.split()
scores={};trace={};registry=[];stages=[];aud=[];base={}
verify=read(X/'audit/source_versions.json')
def val(a):return float(a) if a!='' else None
for z in rows(S/'seal_by_volume.csv'):
 if z['variant']=='C2b':
  base[z['model'],z['case']]={j:val(z[f]) for j,f in zip('PQ mSA Dice TP FP FN bgFP merge split shared'.split(),'PQ3D mSA Dice TP FP FN bgFP Merge Split shared'.split())}
assert set(base)==set(man)
def collect():
 for m,k in man:
  key=m+'_'+k
  j=read(X/'rows'/(key+'.json'))
  assert (m,k)==(j['model'],j['case']) and j['code']==verify['code'][str(X/'flow.py')]
  old={v['variant']:v for v in read(P/'rows'/(key+'.json'))['rows']}
  assert len(j['ids'])==old['V0']['GT'] and len(j['smallIDs'])==old['V0']['smallN']
  trace[m,k]=j
  for v in anchors:
   q=base[m,k] if v=='C2b' else old[v]
   q.update(GT=len(j['ids']),otherFP=q['FP']-q['bgFP'])
   q['RQ']=2*q['TP']/(2*q['TP']+q['FP']+q['FN'])
   q['SQ']=q['PQ']/q['RQ'] if q['TP'] else None
   q['Recall']=q['TP']/q['GT']
   if v=='C2b':
    import pickle
    with (S/'records'/(key+'.pkl')).open('rb') as f:t=pickle.load(f)
    g=t['graph'];u=t['features'];z=u['size']
    ids=set(count(g,(z>0)&~((z<j['K'])&(u['bsum']<.8*z))))
    assert len(ids)==q['TP'] and t['predsha']==j['D']['stages']['hash64']
    q['smallN']=len(j['smallIDs']);q['smallTP']=len(ids.intersection(j['smallIDs']));q['small']=rate(q['smallTP'],q['smallN'])
   scores[m,k,v]=q
  for tag in 'MD':
   a=j[tag]['stages'].copy();assert not a.pop('delta')
   stages.append(dict(model=m,case=k,arm=tag,**a))
   for q in j[tag]['scores']:
    v=q['variant'];assert v in paths and (m,k,v) not in scores
    assert len(set(q['IDs']))==q['TP'] and q['TP']+q['FN']==len(j['ids']) and q['smallTP']==len(set(q['IDs']).intersection(j['smallIDs']))
    assert q['shared']==j[tag]['scores'][0]['shared']
    scores[m,k,v]=q
    registry.append(dict(model=m,case=k,path=v,host=j['host'],pid=j['pid'],start=j['start'],seconds=j['seconds'],peakGiB=j['peak'],in_bytes=j['io']['read_bytes'],status='PASS',mode='CPU replay',valid_mask=j['valid'],GT_sha=j['GThash'],shape=j['grid'],range_BCD=j['ranges'],spacing=j['spacing'],sha_BCD=j['bcd_sha']))
   aud.append(dict(model=m,case=k,path=tag+'64',anchor=a['anchor'],equal_fields=15,SEAL_ID_hash='PASS' if tag=='D' else 'NA',PREV_raw_hash='NA',V0_D64_same=a.get('V0_partition_same'),port='C-order 26 CC; same kernel, wide IDs',evidence='replay + scores, no archived B2 volume'))
 for k in V:
  assert all(len({str(trace[m,k][field]) for m in models})==1 for field in ['valid','ids','smallIDs','spacing','grid','GThash'])
 for m in models:
  assert sum(len(trace[m,k]['smallIDs']) for k in V)==894 and len(trace[m,V[-1]]['smallIDs'])==678
  assert sum(len(trace[m,k]['ids']) for k in V)==3347
 assert len(scores)==1430 and len(registry)==660
 table(X/'registry.csv',registry)
 table(X/'stage_counts.csv',stages)
 table(X/'audit/anchor_equivalence.csv',aud)
 table(X/'per_case.csv',[dict(model=m,seed=20261000+int(m[-2:]),case=k,source=k.split('_')[0],**{a:b for a,b in q.items() if a!='IDs'}) for (m,k,v),q in scores.items() if v in paths])
def avg(a):
 a=[v for v in a if v is not None]
 return fmean(a) if a else None
def delta(a,b):return a-b if a is not None and b is not None else None
sources=sorted({k.split('_')[0] for k in V})
by={s:[k for k in V if k.startswith(s+'_')] for s in sources}
agg={}
def summary():
 for n in (8,11):
  for m,v in itertools.product(models,variants):
   d={k:scores[m,k,v] for k in V}
   q={f:sum(a[f] for a in d.values()) for f in counts}
   q.update(Stem_PQ=d[V[-1]]['PQ'],Stem_small=d[V[-1]]['small'],small_pool=q['smallTP']/q['smallN'])
   for f in rates:
    parts=by.values() if n==8 else [[k] for k in V]
    vals=[avg(d[k].get(f) for k in ks) for ks in parts]
    q[f]=avg(vals)
    if f=='small':
     q['small_den']=sum(x is not None for x in vals)
     if n==8:assert q['small_den']==6
   agg[n,m,v]=q
  for a,v in itertools.product(A,variants):
   pair=[agg[n,a+'-'+s,v] for s in ['15','16']]
   agg[n,a,v]={f:avg(z[f] for z in pair) for f in pair[0]}
  table(X/f'macro{n}.csv',[dict(model=m,path=v,denominator=n,level='pair' if m in A else 'seed',**agg[n,m,v]) for m,v in itertools.product(A+models,variants)])
 for z in rows(S/'seal_summary.csv'):
  v=z['variant']
  if v in anchors:
   q=agg[8,z['model'],v]
   for f,t in zip(['PQ','Stem_PQ','Stem_small','bgFP','mSA','Dice'],['PQ3D','Stem_PQ3D','Stem_small_recall','bgFP','mSA','Dice']):
    assert abs(q[f]-float(z[t]))<1e-12
def transitions():
 out=X/'gt_transitions.tmp'
 sums=[]
 with out.open('w') as fo:
  w=csv.writer(fo);w.writerow(['model','case','after','before','GT_ID','small','state'])
  for m,k,c in itertools.product(models,V,controls):
   a,b=c.split(':');z=trace[m,k]
   small=set(z['smallIDs'])
   left=set(scores[m,k,b]['IDs']);right=set(scores[m,k,a]['IDs'])
   cnt=Counter()
   for i in z['ids']:
    state=('Kept' if i in right else 'Lost') if i in left else ('Gained' if i in right else 'Neither')
    cnt[state]+=1
    if i in small:cnt['small_'+state]+=1
    w.writerow([m,k,a,b,i,int(i in small),state])
   for prefix,n in [('',len(z['ids'])),('small_',len(small))]:
    kp,l,g,ne=[cnt[prefix+s] for s in ('Kept','Lost','Gained','Neither')]
    f='smallTP' if prefix else 'TP'
    assert kp+l+g+ne==n and kp+l==scores[m,k,b][f] and kp+g==scores[m,k,a][f]
   sums.append(dict(model=m,case=k,contrast=c,**{p+s:cnt[p+s] for p in ['','small_'] for s in ('Kept','Lost','Gained','Neither')}))
 out.replace(X/'gt_transitions.csv');table(X/'transition_counts.csv',sums)
def effects():
 out=[];cols=rates+counts
 contrasts=[(m,m,v.split(':')[0],v.split(':')[1]) for m in A for v in controls]
 contrasts+=[('IB',m,v,v) for m in ['H','PIB'] for v in paths]
 contrasts+=[(m,m,v,w) for m in A for v in paths for w in refs]
 for m,l,v,w in contrasts:
  for seed in ['15','16','mean']:
   ids=['15','16'] if seed=='mean' else [seed]
   tag=dict(model=m,other=l,after=v,before=w,seed=seed)
   for n in [8,11]:
    x,y=[agg[n,arm if seed=='mean' else arm+'-'+seed,var] for arm,var in [(m,v),(l,w)]]
    out.append(dict(**tag,unit='macro'+str(n),**{f:delta(x[f],y[f]) for f in cols+extra}))
   for k in V+sources:
    keys=by[k] if k in by else [k]
    e={}
    for field in cols:
     def values(model,variant,j):
      arr=[scores[model+'-'+j,z,variant].get(field) for z in keys]
      return sum(arr) if field in counts else avg(arr)
     e[field]=avg(delta(values(m,v,j),values(l,w,j)) for j in ids)
    out.append(dict(**tag,unit=k,**e))
 table(X/'paired_effects.csv',out)
 return out
if __name__=='__main__':
 collect();summary();transitions();effects()
 print('PASS',len(scores),len(agg))
