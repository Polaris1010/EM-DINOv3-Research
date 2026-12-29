from core import *
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def match(g,p,n,z):
 # disjoint labels: ties at .5 are only ambiguity
 edges=[(i,j,h/(n[i]+z[j]-h)) for j,q in p.items() for i,h in q.items() if 3*h>=n[i]+z[j]]
 if not edges:return 0,0
 a={i:k for k,i in enumerate(sorted(set(i for i,j,v in edges)))}
 b={i:k for k,i in enumerate(sorted(set(j for i,j,v in edges)))}
 y=coo_matrix(([v for i,j,v in edges],([a[i] for i,j,v in edges],[b[j] for i,j,v in edges])),shape=(len(a),len(b))).tocsr()
 k=maximum_bipartite_matching(y,perm_type='column')
 ix=np.where(k>=0)[0]
 return len(ix),float(y[ix,k[ix]].sum())
def one(task):
 m,c,v=task;s,g,t,p,S,n=load(m,c,v);u=s['pred']+s['GT'];base=s['PQ'];T=base*u/2
 best={int(i['id']):float(i['best']) for i in read(B/'attribution'/f'{m}_{c}_{v}.csv')}
 assert abs(sum(best[i] for i in t)-T)<1e-7
 a=dict(model=m,case=c,view=v,**{k:s[k] for k in ('PQ','GT','TP','FP','FN','bgFP','pred')})
 b=dict(a);o=dict(a);hits=set(t.values());cl=Counter();bl=Counter()
 x=D/f'{m}_{c}.size.npy'
 z=None;ids=None
 if x.exists():
  r=np.load(x)
  if v=='V15':r[r<s['K']]=0
  ids=set(np.flatnonzero(r))
  if len(ids)==s['pred'] and set(p)<=ids and abs(2*sum(sum(q.values()) for q in p.values())/(sum(n.values())+int(r.sum()))-s['Dice'])<1e-10:
   z={j:int(r[j]) for j in ids}
   ok=all(abs(max((h/(n[i]+z[j]-h) for j,h in q.items()),default=0)-best[i])<1e-10 for i,q in g.items())
   if not ok:z=None
 if z is not None:
  nn,ss=match(g,p,n,z)
  assert nn==len(t) and abs(ss-T)<1e-7
  a['bgTiny']=sum(z[j]<15 for j in ids-set(p))
  a['bgLarge']=s['bgFP']-a['bgTiny']
 else:a['bgTiny']=a['bgLarge']=None
 fam=defaultdict(list)
 for j,q in p.items():
  i=top(q);fam[i].append(j)
  if j in hits:continue
  if len(g[i])>1:
   cl['split']+=1;tag='Matched' if i in t else 'Unmatched'
   cl['split'+tag]+=1
   if z is not None:
    size='Tiny' if z[j]<15 else 'Large';cl['split'+size]+=1;cl['split'+size+tag]+=1
  else:cl['merge' if len(q)>1 else 'low']+=1
 for k in ['split','splitMatched','splitUnmatched','merge','low']:a[k]=cl[k]
 for k in ('Tiny','Large'):
  for h in ('','Matched','Unmatched'):a['split'+k+h]=cl['split'+k+h] if z is not None else None
 assert sum(a[k] for k in ('bgFP','split','merge','low'))==s['FP']
 pairs=defaultdict(set);shared=defaultdict(set)
 for j,q in p.items():
  for i,l in groups(q):
   pairs[j].add((i,l))
   if S[i]&S[l]:shared[j].add((i,l))
 for i,q in g.items():
  if i in t:continue
  if not q:typ='miss'
  elif any(len(p[j])>1 for j in q):typ='merge'
  elif len(q)>1:typ='split'
  else:typ='low'
  bl[typ]+=1
  if any(S[i]&S[l] for j in q for l in p[j] if i!=l):bl['share']+=1
  if q and len(p[top(q)])>1:bl['majorMerge']+=1
  if not S[i]:bl['noSeed']+=1
  if not S[i] and not q:bl['missNoSeed']+=1
  if not S[i] and q:bl['overlapNoSeed']+=1
 assert sum(bl[h] for h in ('merge','split','low','miss'))==s['FN']
 b.update({k:bl[k] for k in 'merge share majorMerge split low miss noSeed missNoSeed overlapNoSeed'.split()})
 b['shared_pairs']=len(set().union(*shared.values()))
 b['XY_only']=b['Z_only']=b['mixed']=b['remote']=b['split_axis']=None
 o.update(O1=None,O2=None,O3=None,O4=None,O5tiny=None,O5=2*T/(u-s['bgFP']),O6=(2*T+2*b['miss'])/(u+b['miss']))
 assert abs(o['O5']-s['pq_no_bg'])<1e-8
 if z is not None:
  o['O5tiny']=2*T/(u-a['bgTiny'])
  # exact union of predictions with same dominant GT
  p4={};z4={}
  for i,js in fam.items():
   d=Counter()
   for j in js:d.update(p[j])
   p4[i]=d;z4[i]=sum(z[j] for j in js)
  o['O4']=2*match(g,p4,n,z4)[1]/(len(n)+s['bgFP']+len(p4))
  p3={};z3={};new=max(ids,default=0)
  for j,q in p.items():
   if j not in shared:p3[j]=q;z3[j]=z[j];continue
   part=set().union(*shared[j])
   anchor=top({i:q[i] for i in part})
   left=part-{anchor}
   p3[j]={i:h for i,h in q.items() if i not in left}
   z3[j]=z[j]-sum(q[i] for i in left)
   for i in left:
    new+=1;p3[new]={i:q[i]};z3[new]=q[i]
  o['O3']=2*match(g,p3,n,z3)[1]/(len(n)+s['bgFP']+len(p3))
 o['sizes_verified']=int(z is not None)
 for name in ['O1','O2','O3','O4','O5tiny','O5','O6']:
  o[name+'_pp']=100*(o[name]-base) if o[name]!=None else None
 return a,b,o
if __name__=='__main__':
 with ProcessPoolExecutor(6) as pool:data=list(pool.map(one,itertools.product(M,V,['V0','V15'])))
 for j in range(3):
  r=[t[j] for t in data]
  print(j,len(r),sum(x.get('sizes_verified',0) for x in r))
  write('work'+str(j)+'.csv',r)

