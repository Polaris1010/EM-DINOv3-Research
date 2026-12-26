import sys,os
from pathlib import Path
out=Path(__file__).parent
sys.path.insert(0,str(out.parent))
src=(out.parent/'score78.py').read_text()
exec(src[:src.index(' del seeds')])
assert key!=ts.pyra and key not in mb78.M
s=VolumeScore()
gids=np.array([gt.max()])
counts=np.zeros((5,int(gids.max())+1),np.int64)
adj=set()
for z in range(len(gt)):
 s.add(gt[z],pred[z],ok[z])
 x=gt[z];fg=(x>0)&ok[z]
 bc=(B[z]>.85)&(C[z]<.5)
 for a,m in enumerate((B[z]>.5,B[z]>.85,bc,bc&(D[z]>.25),seeds[z]>0)):
  counts[a]+=np.bincount(x[fg&m],minlength=counts.shape[1])
 for ax in range(3):
  if ax==0 and z==0:continue
  if ax==0:l,r,u=x,gt[z-1],fg&ok[z-1]
  else:
   sl=(slice(None,-1),slice(None)) if ax==1 else (slice(None),slice(None,-1))
   sr=(slice(1,None),slice(None)) if ax==1 else (slice(None),slice(1,None))
   l,r,u=x[sl],x[sr],fg[sl]&ok[z][sr]
  sel=u&(r>0)&(l!=r)
  if sel.any():adj.update(zip(l[sel].tolist(),r[sel].tolist()))
adj|={(b,a) for a,b in adj}
del seeds
g,p,h=s.gt,s.pred,s.overlaps
old=matching(g,p,h,50)
sizes=np.bincount(pred.ravel())
pv={j:n for j,n in p.items() if sizes[j]>=K}
hv={(i,j):n for (i,j),n in h.items() if j in pv}
new=matching(g,pv,hv,50)
for q,pp,v in [(old,p,'V0'),(new,pv,'V15')]:
 a=next(a for a in json.load(open(root/'BCD.json')) if a['volume']==v)
 assert (len(q),len(pp)-len(q),len(g)-len(q))==(a['TP'],a['FP'],a['FN'])
 assert abs(2*sum(iou for j,iou in q.values())/(len(g)+len(pp))-a['PQ'])<1e-8
print('verified',model,key,len(new))
from collections import defaultdict
by=defaultdict(list);owners=defaultdict(list)
for (i,j),n in hv.items():
 by[i].append((n,j))
 if 2*n>=g[i]:owners[j].append(i)
rows=[]
for i,n in g.items():
 b,hi,bc,raw,kept=map(int,counts[:,i])
 parts=by[i];over,j=max(parts,default=(0,0))
 shared=[int(u) for u in owners[j] if (i,u) in adj] if over*2>=n else []
 reason=('TP' if i in new else 'filtered_match' if i in old else 'weak_B' if 2*b<n else 'no_high_B' if not hi else 'C_block' if not bc else 'D_block' if not raw else 'seed_filter' if not kept else 'adjacent_merge' if shared else 'fragmented' if len(parts)>1 and 2*over<n and 2*sum(t for t,_ in parts)>=n else 'no_overlap' if not parts else 'low_IoU')
 rows.append(dict(gt=int(i),vox=int(n),B=b,hi=hi,BC=bc,raw=raw,kept=kept,match0=i in old,match15=i in new,category=reason,majority_adjacent=shared,pieces=len(parts),max_inter=int(over),best_iou=max([a/(n+pv[t]-a) for a,t in parts],default=0.)))
save(out/(model+'_'+key+'.json'),rows)
