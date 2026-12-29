from plan import *
import traceback,resource,cc3d
src=(O/'score.py').read_text().split('model,key=sys.argv')[0].replace('from audit import *','').replace('from revised_sources import check','')
exec(src)
def overlaps(a):
 h=defaultdict(set)
 for i in range(len(gt)):
  mask=ok[i]&(gt[i]>0)&(a[i]>0)
  vals=(gt[i][mask].astype('int64')<<32)+a[i][mask]
  for v in np.unique(vals):h[int(v>>32)].add(int(v&4294967295))
 return h
def relations(h):
 rev=defaultdict(set)
 for a,v in h.items():
  for i in v:rev[i].add(a)
 pairs={p for s in rev.values() for p in itertools.combinations(sorted(s),2)}
 return sorted(pairs),sorted(a for a,v in h.items() if len(v)>1)
def summary(h):
 a,b=relations(h)
 return dict(shared=len(set(itertools.chain(*a))),shared_pairs=a,fragmented=b,covered=sorted(h))
def contactmap(k):
 dst=U/'cache'/(k+'_contact.npz')
 if dst.exists():
  with np.load(dst) as q:return {n:q[n] for n in q}
 r=defaultdict(list)
 for z,x in enumerate(gt):
  for ax,off in enumerate((1,x.shape[1],x.size)):
   zz=z+int(ax==2)
   if zz>=len(gt):continue
   i,j=[(np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:],np.s_[:,:])][ax]
   l,t=x[i],gt[zz][j];m=(l>0)&(t>0)&(l!=t)&ok[z][i]&ok[zz][j]
   y,w=np.nonzero(m)
   if not len(y):continue
   a,b=l[y,w].astype('i8'),t[y,w].astype('i8')
   key2=(np.minimum(a,b)<<32)+np.maximum(a,b)
   pos=z*x.size+y*x.shape[1]+w
   order=key2.argsort()
   for sub in np.split(order,np.where(np.diff(key2[order]))[0]+1):
    v=key2[sub[0]]
    r[f'{v>>32}_{v&4294967295}'].extend([pos[sub],pos[sub]+off])
 data={n:np.unique(np.concatenate(v)) for n,v in r.items()}
 tmp=U/'tmp'/(k+str(os.getpid())+'.npz')
 np.savez(tmp,**data);tmp.replace(dst)
 return data
def calc(m,k,j):
 global gt,ok,valid,contact
 start=time.time()
 import core
 gt,ok=core.gt(k);sp=spacing(k)
 valid=int(ok.sum());K=math.ceil(15e6/np.prod(sp))
 path=folder(m,k) if j=='unit' else root(m,k,j)
 ready=read(path/('READY' if j=='unit' else 'ready'))
 if j!='unit':assert ready['key']==fingerprint(m,k,j)
 cost=ready.get('cost',ready)
 b,c,d=[np.load(path/f'{i}.npy',mmap_mode='r') for i in range(3)]
 assert b.shape==gt.shape==ok.shape==c.shape==d.shape
 inter=contactmap(k)
 contact=set(int(x) for s in inter for x in s.split('_'))
 fg=b>.50
 true=(gt>0)&ok
 fgDice=2*int((fg&true).sum())/int(true.sum()+(fg&ok).sum())
 seeds,n=nd.label((b>.85)&(c<.5)&(d>.25),np.ones((3,3,3)),output=np.int32)
 raw=summary(overlaps(seeds))
 drop(seeds,20)
 seeds[~fg]=0
 hh=overlaps(seeds)
 sm=summary(hh)
 count=int(np.count_nonzero(np.bincount(seeds.ravel())[1:]))
 info=dict(case=k,model=m,variant=j,amp=mult(m,j),key=fingerprint(m,k,j),K=K,fgDice=fgDice,raw=n,kept=count,marker=stamp(seeds),GPU_seconds=cost.get('seconds',cost.get('sec')),GiB=cost.get('peak_gpu',cost.get('peak')))
 interface={}
 for pair,ids in inter.items():
  u,v=map(int,pair.split('_'))
  x,y,z=[t.reshape(-1)[ids] for t in [b,c,d]]
  a=dict(n=len(x),low=mean(y<.30),dpass=mean(z>.25),passed=mean((x>.85)&(y<.5)&(z>.25)),independent=int(bool(hh.get(u) and hh.get(v) and not hh[u]&hh[v])))
  for ch,t in zip('BCD',[x,y,z]):
   a[ch]=mean(t)
   for pct,num in zip([10,25,50,75,90],np.percentile(t,[10,25,50,75,90])):a[ch+str(pct)]=float(num)
  interface[pair]=a
 pred=cc3d.connected_components(bounded_bcd(d,seeds,fg),connectivity=6,out_dtype=np.uint32) if count else np.zeros(gt.shape,np.uint32)
 del seeds,fg,true
 out=dict(info=info,pre=raw,post=sm,interfaces=interface)

 for vol in ['V0','V15']:
  if vol=='V15':drop(pred,K)
  stats,hit,p,_,gp=score(pred)
  if j=='unit':
   old=next(x for x in read(path/'BCD.json') if x['volume']==vol)
   for field in ['PQ','TP','FP','FN','mSA','Dice']:assert abs(old[field]-stats[field])<1e-7,(field,stats[field],old[field])
  graph=VolumeScore()
  for i in range(len(gt)):graph.add(gt[i],pred[i],ok[i])
  h=defaultdict(set);anyh=defaultdict(set)
  for (i,q),n0 in graph.overlaps.items():
   anyh[int(i)].add(int(q))
   if 2*n0>=graph.gt[i]:h[int(i)].add(int(q))
  pairs,_=relations(h);ap,split=relations(anyh)
  g={int(i):int(n) for i,n in graph.gt.items()}
  stats['pred']=len(p)
  out[vol]=dict(metrics=stats,match=sorted(map(int,hit)),major=pairs,merge_pairs=ap,split=split,gt=g,contact=sorted(contact),edges=[[int(i),int(q),int(v)] for (i,q),v in graph.overlaps.items()])
 info.update(cpu_wall=time.time()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
 dump(result(m,k,j),out)
 print(time.ctime(),m,k,j,out['V0']['metrics']['PQ'],info['cpu_wall'],flush=True)
if __name__=='__main__':
 slot=int(sys.argv[1])
 tasks=[(m,k,j) for j in ['a008','a005','mid','up','unit','an008','a01','a025','a05','a0']+phases for k in valorder() for m in ['P','15','16','10'] if j in order(m)]
 while True:
  left=False
  for m,k,j in tasks:
   if result(m,k,j).exists():continue
   left=True
   if j!='unit' and not (root(m,k,j)/'ready').exists():continue
   if mem()<100:break
   try:guard('score2_'+key(m,k,j))
   except FileExistsError:continue
   try:calc(m,k,j)
   except Exception:
    dump(U/'status'/('score2_'+key(m,k,j)+'.fail'),dict(error=traceback.format_exc()))
    raise
   break
  else:
   if not left:break
   timewait(25)
   continue
  if mem()<100:timewait(30)
