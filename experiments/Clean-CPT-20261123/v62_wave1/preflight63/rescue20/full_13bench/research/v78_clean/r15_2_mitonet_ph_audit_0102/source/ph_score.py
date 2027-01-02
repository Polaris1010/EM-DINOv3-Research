from vol import *
from independent import *
assert not os.environ['CUDA_VISIBLE_DEVICES']
P=Path('f5');L=P/'scores';L.mkdir(exist_ok=True)
def check(q,j):
 f=read(q);assert f['checkpoint']==read(X/'audit/ph_gate.json')['weights'][f['model']] and f['protocol']==sha(P/'SHA256SUMS')
 assert f['CNN_REAL']==f['CNN_REPEAT'] and f['VFM_REAL']==f['VFM_REPEAT']
 a=[]
 for s in ('REAL','REPEAT'):
  p=q.with_name(q.stem+'_'+s+'.npy')
  assert sha(p)==f[s]
  a.append(np.load(p))
 return f,a
def solve(q,a,o,g,ok):
 m=q['model'];rows=[]
 for mode,p,other in [('REAL',a,o),('REPEAT',o,a)]:
  for view,b in solve2(p):
   mark=markers(p,view.startswith('R7'))
   for policy,y in [('native',g),('split4',islands(g))]:
    h=acc(y[None],b[None],ok[None])
    if not h[0] and not h[1]:
     rows.append(dict(model=m,seed=int(m[-2:]),arm=m.split('-')[0],case=q['case'],source=q['source'],z=q['z'],native=q['native'],context=mode,view=view,GTpolicy=policy,valid=int(ok.sum()),GT=0,pred=0,TP=0,FP=0,FN=0,bgFP=0,condition='DOUBLE_EMPTY_NA',**{k+'_MAE':float(np.abs(p[i]-other[i])[ok].mean()) for i,k in enumerate('BCD')}))
     continue
    v,e=stat(*h)
    z,hit=independent(*counts(y[ok],b[ok]))
    assert all(abs(v[t]-z[t])<1e-10 for t in ['PQ','mSA','Dice','TP','FP','FN'])
    gg,pp,hh=acc(y[None],mark[None],ok[None])
    sets=defaultdict(set)
    for i,j in hh:sets[j].add(i)
    shared=set().union(*(s for s in sets.values() if len(s)>1))
    ng=len(gg);peaks=nd.maximum(p[2],y,list(gg)) if ng else []
    rows.append(dict(model=m,seed=int(m[-2:]),arm=m.split('-')[0],case=q['case'],source=q['source'],z=q['z'],native=q['native'],context=mode,view=view,GTpolicy=policy,valid=int(ok.sum()),shared=len(shared)/ng if ng else None,no_seed=(ng-len({i for i,j in hh}))/ng if ng else None,Dpeak=float(np.mean(peaks)) if ng else None,merge=len(e['merge']),**v,**{k+'_MAE':float(np.abs(p[i]-other[i])[ok].mean()) for i,k in enumerate('BCD')}))
 return rows
jobs=[(r['model'],r['case']) for r in tab(P/'cache_decisions.csv')]
planes=tab(P/'planes.csv')
for _pass in range(1):
 for k in keys:
  todo=[]
  for m,_ in [t for t in jobs if t[1]==k]:
   f=L/(m+'_'+k+'.json')
   if f.exists():continue
   qs=[P/m/(k+'_'+r['z']+'.json') for r in planes if r['case']==k]
   if all(t.exists() for t in qs):todo.append((m,f,qs))
  if not todo:continue
  assert budget()['safe']>30
  ok=mask(k);g=np.asanyarray(rs.nib.load(paths(k)[1]).dataobj).T
  for m,f,qs in todo:
   rows=[];logs=[];isle=[]
   for j in qs:
    r,(a,b)=check(j,k);u=int(r['native'])
    y=g[u];v=ok[u] if ok is not None else np.ones(y.shape,bool)
    y=np.where(v,y,0).astype('i')
    u0,pp,hh=acc(y[None],islands(y)[None],None)
    cnt=Counter(i for i,jj in hh)
    isle.append(dict(case=k,z=r['z'],GT=len(u0),islands=len(pp),multi=sum(a>1 for a in cnt.values())))
    logs.append(r);rows+=solve(r,a,b,y,v)
   save(f,dict(rows=rows,logs=logs,islands=isle));print(m,k,len(rows),flush=True)
  del g,ok
 n=sum((L/(m+'_'+k+'.json')).exists() for m,k in jobs)
 assert n==33

a=[read(L/(m+'_'+k+'.json')) for m,k in jobs]
write(P/'per_plane.csv',[x for r in a for x in r['rows']])
write(P/'pair_hashes.csv',[x for r in a for x in r['logs']])
write(P/'gt_islands.csv',list({(x['case'],x['z']):x for r in a for x in r['islands']}.values()))

