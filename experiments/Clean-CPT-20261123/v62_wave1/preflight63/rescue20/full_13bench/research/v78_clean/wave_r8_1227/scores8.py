from base8 import *
from plan import stamp,mem,timewait
import resource,traceback,cc3d
src=(U/'metrics2.py').read_text()
exec(src[src.index('src=(O/'):src.index('def contactmap')])
def calc(m,k):
 global gt,ok,valid,contact
 import core
 start=time.time()
 gt,ok=core.gt(k);valid=int(ok.sum());sp=spacing(k)
 K=math.ceil(15e6/np.prod(sp))
 with np.load(U/'cache'/(k+'_contact.npz')) as z:contact=set(int(id) for q in z.files for id in q.split('_'))
 if m.startswith('G'):
  j=m[1];d=np.load(Y/'geometry'/(k+j+'.npy'),mmap_mode='r')
 if m.startswith('G') and len(m)==2:
  b=(gt>0)&ok
  c=(nd.maximum_filter(gt,footprint=nd.generate_binary_structure(3,1))!=nd.minimum_filter(gt,footprint=nd.generate_binary_structure(3,1)))&ok
  cost={}
 else:
  p=rel('C4-15' if m.startswith('G') else m,k)
  cost=read(p/'ready')
  b,c,d0=[np.load(p/f'{i}.npy',mmap_mode='r') for i in range(3)]
  if not m.startswith('G'):d=d0
 assert b.shape==c.shape==d.shape==gt.shape
 fg=b>.5
 seeds,n=nd.label((b>.85)&(c<.5)&(d>.25),np.ones((3,3,3)),output=np.int32)
 raw=overlaps(seeds)
 drop(seeds,20);seeds[~fg]=0
 hh=overlaps(seeds);mark=stamp(seeds)
 shared=set(itertools.chain(*relations(hh)[0]))
 items=set(map(int,np.unique(gt[ok])))-{0}
 info=dict(model=m,case=k,source=k.split('_')[0],marker=mark,K=K,seedCC=n,shared=len(shared)/len(items),contactShared=rate(len(shared&contact),len(contact)),zero=1-len(hh)/len(items),multi=sum(len(v)>1 for v in raw.values())/len(items),gpu_sec=cost.get('sec'),peak=cost.get('peak'))

 if m.startswith('G'):
  table(Y/'geometry'/(m+k+'.csv'),[dict(model=m,case=k,id=i,raw=len(raw.get(i,())),kept=len(hh.get(i,())),shared=int(i in shared)) for i in sorted(items)])
 pred=cc3d.connected_components(bounded_bcd(d,seeds,fg),connectivity=6,out_dtype=np.uint32) if hh or seeds.any() else np.zeros(gt.shape,np.uint32)
 del seeds
 rows=[]
 for v in ['V0','V15']:
  if v=='V15':drop(pred,K)
  stats,hits,pp,pov,groups=score(pred)
  graph=VolumeScore()
  for z in range(len(gt)):graph.add(gt[z],pred[z],ok[z])
  g=graph.gt;small={i for i,n in g.items() if n<K}
  p2g=defaultdict(set);g2p=defaultdict(set);major=defaultdict(set)
  for (i,j),n in graph.overlaps.items():
   p2g[j].add(i);g2p[i].add(j)
   if n*2>=g[i]:major[j].add(i)
  hit=set(hits);hp={j for j,_ in hits.values()}
  fp=set(pp)-hp
  zero=sum(not p2g[j] for j in fp)
  mixedfp=sum(bool(p2g[j]&hit) for j in fp)
  assert zero==stats['bgFP']
  seen=set();clusters=0
  for i in g:
   if i in seen or not g2p[i]:continue
   todo=[i];members=set();preds=set()
   while todo:
    t=todo.pop()
    if t in seen:continue
    seen.add(t);members.add(t)
    for l in g2p[t]:
     if l not in preds:preds.add(l);todo.extend(p2g[l])
   if len(members)>1 or len(preds)>1:clusters+=1
  div=stats['TP']+.5*(stats['FP']-zero+stats['FN'])
  if v=='V0':before=hp,fp
  rows.append(dict(**info,**stats,volume=v,pred=len(pp),recall=rate(len(hit),len(g)),small=rate(len(small&hit),len(small)),isolated=rate(len(hit-contact),len(items-contact)),pq_no_bg=rate(sum(x[1] for x in hits.values()),div),strongMerge=sum(len(x)>1 for x in major.values()),clusters=clusters,FPmatched=mixedfp,FPunmatched=len(fp)-mixedfp-zero,deletedTP=len(before[0]-set(pp)),deletedFP=len(before[1]-set(pp)),sec=time.time()-start))
 dump(scorefile(m,k),rows)
 print(m,k,rows[0]['PQ'],rows[1]['PQ'])
if __name__=='__main__':
 pool=sys.argv[1]
 if pool=='G':queue=[(f'G{j}',k) for k in V for j in range(3)]
 elif pool=='A':queue=[(f'A{j}',k) for j in range(4) for k in [V[0],V[3],V[-1]]]
 else:queue=[(m,k) for k in V for m in jobs+['G0bc','G1bc','G2bc']]
 while True:
  remain=False
  for m,k in queue:
   if scorefile(m,k).exists():continue
   remain=True
   ready=Y/'geometry'/(k+'.ok') if pool=='G' else rel('C4-15' if m.startswith('G') else m,k)/'ready'
   if not ready.is_file() or mem()<130:continue
   if not reserve('score_'+m+k):continue
   try:calc(m,k)
   except Exception:
    dump(Y/'status'/('fail_'+m+k),dict(reason=traceback.format_exc()));raise
   break
  else:
   if not remain:break
   timewait(30)
