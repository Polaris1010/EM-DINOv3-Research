from base8 import *
AD=Y/'attribution'
def probs(gt,ok,b,c,d,raw,flt,hh):
 rev=defaultdict(set)
 for i,keys in hh.items():
  for j in keys:rev[j].add(i)
 out={}
 for i,box in enumerate(nd.find_objects(gt),1):
  if not box:continue
  mask=(gt[box]==i)&ok[box];n=int(mask.sum())
  if not n:continue
  x,y,z=[np.asarray(t[box][mask],np.float32) for t in (b,c,d)]
  assert all(np.isfinite(t).all() and t.min()>=0 and t.max()<=1 for t in (x,y,z))
  B=x>.85;C=y<.5;D=z>.25
  r=dict(id=i,n=n,raw=sorted(raw.get(i,())),filtered=sorted(flt.get(i,())),kept=sorted(hh.get(i,())),other=len(set().union(*(rev[q] for q in hh.get(i,())))-{i}))
  for name,u in zip(('FG','B','C','D','BC','BD','CD','BCD'),(x>.5,B,C,D,B&C,B&D,C&D,B&C&D)):
   r[name]=int(u.sum());r[name+'_rate']=r[name]/n
  for name,t in zip(('b','c','d','dBC'),(x,y,z,z[B&C])):
   for k,q in zip(('10','50','90','max'),np.quantile(t,[.1,.5,.9,1]) if t.size else [None]*4):r[name+k]=q
   if name.startswith('d'):r[name+'margin']=float(t.max())-.25 if t.size else None
  r['block']=next((s for s in ('FG','B','BC','BCD','raw','filtered','kept') if not r[s]),'seeded')
  r['relax']=','.join(t for t,test in [('B','CD'),('C','BD'),('D','BC')] if r[test] and not r['BCD'])
  out[i]=r
 return out
def graph9(m,k,v,graph,hits,detail,earlier,sp):
 p2g=defaultdict(set);g2p=defaultdict(set)
 for i,j in graph.overlaps:p2g[j].add(i);g2p[i].add(j)
 out=[];seen=set()
 for root in sorted(graph.gt):
  if root in seen:continue
  g=set();p=set();stack=[root]
  while stack:
   i=stack.pop()
   if i in g:continue
   g.add(i)
   for j in g2p[i]-p:p.add(j);stack.extend(p2g[j])
  seen.update(g)
  typ='none' if not p else 'many' if min(len(g),len(p))>1 else 'merge' if len(g)>1 else 'split' if len(p)>1 else 'lowIoU'
  for i in g:
   r=detail[i];n=graph.gt[i];assert n==r['n']
   ov={int(j):int(graph.overlaps[i,j]) for j in sorted(g2p[i])}
   best=max([a/(n+graph.pred[j]-a) for j,a in ov.items()] or [0])
   lost=i in earlier and earlier[i][0] not in graph.pred
   failure='hit' if i in hits else 'V15drop' if lost else 'competition' if best>=.5 else typ
   out.append(dict(model=m,case=k,view=v,**r,cluster=root,ng=len(g),npred=len(p),graph=typ,edges=ov,best=best,nOverlap=len(ov),match=hits.get(i,(None,))[0],tp=int(i in hits),deleted=int(lost),failure=failure,version='v24576012'))
 assert len(out)==len(detail)
 table(AD/f'{m}_{k}_{v}.csv',out)
