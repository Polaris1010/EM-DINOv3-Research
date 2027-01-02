from mscore import *
def sparse(y,p,m):
 # independent enumeration via finite array slices and arithmetic encoding, no scorer matching.
 g=Counter();r=Counter();o=Counter()
 base=int(p.max())+1
 assert base*(int(y.max())+1)<2**63
 x=y.reshape(-1);z=p.reshape(-1)
 mm=None if m is None else m.reshape(-1)
 for l in range(0,len(x),1<<22):
  a=x[l:l+(1<<22)];b=z[l:l+(1<<22)]
  if m is not None:
   v=mm[l:l+(1<<22)];a=a[v];b=b[v]
  c=(a>0)|(b>0)
  u,t=np.unique(a[c].astype('i8')*base+b[c],return_counts=True)
  for pair,n in zip(u.tolist(),t.tolist()):
   i,j=divmod(pair,base)
   if i:g[i]+=n
   if j:r[j]+=n
   if i and j:o[i,j]+=n
 return g,r,o
def recheck(mode,k,dest):
 a=read(dest);z=a['metrics'];e=a['counts']
 v,pr,y,m=inputs(mode,k)
 g,p,h=sparse(y,pr,m)
 assert g==dict(e['g']) and p==dict(e['p']) and h=={(i,j):s for i,j,s in e['h']}
 r,_=independent(g,p,h)
 keys=['PQ','IoU','Dice','TP','FP','FN','F1_50','F1_75','GT','pred','mSA']+['SA'+str(i) for i in range(50,100,5)]
 diff=max(abs(z[n]-r[n]) for n in keys)
 assert diff<=1e-10,(mode,k,diff)
 assert all(z[i]==r[i] for i in ['TP','FP','FN','GT','pred'])
 return dict(case=k,mode=mode,raw_json=sha(dest),sha=v['hash'],delta_max=diff,**{i:r[i] for i in keys},AP50=r['SA50'],AP75=r['SA75'])
if __name__=='__main__':
 V=X/'audit/recount';V.mkdir(exist_ok=True)
 for mode,k,dest in jobs():
  f=V/dest.name
  if f.exists() or not dest.exists():continue
  try:
   assert budget()['safe']>46
   save(f,recheck(mode,k,dest))
   if mode[0]!='T':print(mode,k,'pass')
  except Exception:
   traceback.print_exc();break
 write('audit/recount.csv',[read(q) for q in sorted(V.glob('*.json'))])
 print('COMPLETE ROWS',len(tab('audit/recount.csv')))
