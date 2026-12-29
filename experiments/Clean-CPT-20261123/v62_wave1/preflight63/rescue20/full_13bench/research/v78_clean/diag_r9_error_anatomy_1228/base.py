from core import *
def run(args):
 m,c,v=args;s,g,t,p,S,n=load(m,c,v)
 a=dict(model=m,case=c,view=v,**{k:s[k] for k in ('PQ','GT','TP','FP','FN','bgFP','pred')})
 b=dict(a);z=Counter();y=Counter();hits=set(t.values())
 for k,q in p.items():
  if k in hits:continue
  i=top(q)
  if len(g[i])>=2:z['split']+=1;z['matched' if i in t else 'unmatched']+=1
  elif len(q)>1:z['merge']+=1
  else:z['low']+=1
 for i,q in g.items():
  if i in t:continue
  if not q:typ='miss'
  elif any(len(p[k])>1 for k in q):
   typ='merge'
   if any(any(S[j]&S[i] for j in p[k] if i!=j) for k in q):y['share']+=1
  elif len(q)>1:typ='split'
  else:typ='low'
  y[typ]+=1
  if not S[i]:y['noSeed']+=1
 assert s['bgFP']+z['split']+z['merge']+z['low']==s['FP']
 assert sum(y[h] for h in ('merge','split','low','miss'))==s['FN']
 a.update({k:z[k] for k in 'split matched unmatched merge low'.split()})
 b.update({k:y[k] for k in 'merge share split low miss noSeed'.split()})
 u=s['pred']+s['GT'];f=s['PQ']*u
 a['delbg']=f/(u-s['bgFP']);a['fillmiss']=(f+2*y['miss'])/(u+y['miss'])
 assert abs(a['delbg']-s['pq_no_bg'])<1e-8
 return a,b
if __name__=='__main__':
 with ProcessPoolExecutor(6) as pool:r=list(pool.map(run,itertools.product(M,V,['V0','V15'])))
 for j in (0,1):
  w=[q[j] for q in r];write('raw'+str(j)+'.csv',w)
  print('rows',len(w))
