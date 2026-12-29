from factor import *
from record8 import add
import torch
from collections import Counter
A=Y/'attribution'
def checkpoints():
 ck=[];pin=None
 for m,t in itertools.product(jobs,(200,2000,6000,10000)):
  f=path(m)/f'iteration_{t}.pth'
  x=torch.load(f,map_location='cpu',mmap=True,weights_only=False)
  r=path(m)/f'rng_{t}.pt'
  z=torch.load(r,map_location='cpu',weights_only=False)
  assert z['step']==t and z['cem']==t//4 and all(k in z for k in ['cuda','numpy','py','cpu','scheduler'])
  assert x['network_weights'] and x['optimizer_state']['state']
  q=read(L/f'{m}_{t}.json')
  assert q['hash']==sha(f)
  u=[(s['case'],s['frac'],s['sha']) for s in q['samples']]
  if pin==None:pin=u
  assert len(set(u))==33 and pin==u
  a=np.asarray([s['stats'] for s in q['samples']]).reshape(33,2,7)
  assert np.isfinite(a).all() and np.array_equal(a[:,:,5],a[:,:,3]*[.5,1.])
  e=read(path(m)/f'paired{t}.json')
  assert e['steps']==t and e['ME2']==3*t//4 and e['CEM']==t//4
  h=dict(model=m,step=t,weight=q['hash'],rng=sha(r),window=digest(pin),**e)
  for i in (0,1):
   v=a[:,i,5]/np.maximum(1e-12,a[:,i,1])
   h.update({str(i+2)+k:b for k,b in zip(['mean','p95','max'],[v.mean(),np.quantile(v,.95),v.max()])})
  ck.append(h)
  del x,z
 assert len(ck)==28
 for seed,t in itertools.product(('15','16'),(200,2000,6000,10000)):
  for k in ('sha','cnn','initfusion','whole','interval','labels'):
   assert len({x[k] for x in ck if x['model'].endswith(seed) and x['step']==t})==1,(seed,t,k)
 table(Y/'audit/checkpoints.csv',ck)
 print('verified',len(ck))
def prove():
 d=rows(L/'per_case.csv')
 assert len(d)==176 and len(set((x['model'],x['case'],x['volume']) for x in d))==176
 for n in [8,11]:
  for y in rows(L/f'macro{n}.csv'):
   if y['model'] not in models:continue
   z=[x for x in d if x['model']==y['model'] and x['volume']==y['view']]
   assert set(i['case'] for i in z)==set(V)
   for f in 'PQ mSA Dice recall small shared bgFP merge split'.split():
    u=[i for i in z if i[f]]
    b=Counter(group(i['case']) if n==8 else i['case'] for i in u)
    if u:assert abs(sum(float(i[f])/b[group(i['case']) if n==8 else i['case']] for i in u)/len(b)-float(y[f]))<1e-9
 chk=rows(F9/'interaction_check.csv')
 assert max(abs(float(x['error'])) for x in chk)<1e-9
 g=rows(A/'gt_transitions.csv')
 assert len(set((x['K'],x['M'],x['view'],x['case'],x['id']) for x in g))==len(g)==10*len(rows(A/'morphology.csv'))
 h=[]
 for k in sorted(set(x['K'] for x in g)):
  for v in vs:
   z=[x for x in g if x['K']==k and x['view']==v]
   for c in V:
    for size in ['all','small','other']:
     u=[i for i in z if i['case']==c and (size=='all' or i['size']==size)]
     n=len(u);a=sum(int(i['K_tp']) for i in u);b=sum(int(i['M_tp']) for i in u)
     t=Counter(i['state'] for i in u)
     assert a==t['Kept']+t['Lost'] and b==t['Kept']+t['Gained'] and sum(t[j] for j in ('Lost','Gained','Neither','Kept'))==n
     if n:assert abs((t['Gained']-t['Lost'])/n-(b/n-a/n))<1e-12
     h.append(dict(K=k,view=v,case=c,size=size,n=n,tpK=a,tpM=b,**t))
 table(Y/'audit/balance.csv',h)
 print(len(d),len(g),len(chk),len(h))
if __name__=='__main__':
 if 'check' in sys.argv:checkpoints()
 if 'prove' in sys.argv:prove()
