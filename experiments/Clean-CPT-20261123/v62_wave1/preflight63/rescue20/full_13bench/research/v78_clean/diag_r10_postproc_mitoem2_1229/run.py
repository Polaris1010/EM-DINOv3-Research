from base8 import *
import traceback,resource,cc3d,inspect
from concurrent.futures import ProcessPoolExecutor
src=(U/'metrics2.py').read_text()
exec(src[src.index('src=(O/'):src.index('def contactmap')])
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and host()=='99'
X=Path(__file__).resolve().parent
assert X==Path(os.environ['u'])/'diag_r10_postproc_mitoem2_1229'
Q=Path(os.environ['b'])
models=[m+'-'+j for m in ['H','HM','IB','PIB'] for j in ['15','16']]
A=['V0','V_vox64','V1','V3','V5','V10','V15']
D=['B0','B1','B2','B3']
def location(m,k):
 assert m in models and k in V
 r=Y if 'IB' in m else Q
 return (E if m=='H-15' else r)/'cache'/(m+'_'+k),r/'score'/(m+'_'+k+'.json')
def stamp(a):return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()
def gsize(a):
 vals=np.zeros(int(a.max())+1,'i8')
 for sl in a:vals+=np.bincount(sl.ravel(),minlength=len(vals))
 return vals
def graph(a):
 g=VolumeScore()
 for iz in range(len(gt)):g.add(gt[iz],a[iz],ok[iz])
 return g
def stats(s,keep,key,shared,seedN):
 g=s.gt;p={j:n for j,n in s.pred.items() if keep[j]}
 h={(i,j):n for (i,j),n in s.overlaps.items() if keep[j]}
 hit=matching(g,p,h,50);tp=len(hit);n=len(g)+len(p)
 sa=[]
 for t in range(50,96,5):
  l=len(matching(g,p,h,t));sa.append(l/(n-l))
 pg=Counter(j for i,j in h);gp=Counter(i for i,j in h)
 small={i for i,v in g.items() if v<K}
 return dict(variant=key,PQ=2*sum(f for _,f in hit.values())/n,mSA=np.mean(sa),Dice=2*sum(h.values())/(sum(g.values())+sum(p.values())),
   small=rate(len(small&hit.keys()),len(small)),smallTP=len(small&hit.keys()),smallN=len(small),TP=tp,FP=len(p)-tp,FN=len(g)-tp,
   GT=len(g),bgFP=len(p)-len(pg),merge=sum(q>1 for q in pg.values()),split=sum(q>1 for q in gp.values()),shared=shared,seedN=seedN)
def seedinfo(a):
 rev=defaultdict(set)
 for i,v in overlaps(a).items():
  for j in v:rev[j].add(i)
 return len(set().union(*(v for v in rev.values() if len(v)>1)))/total,int(np.count_nonzero(gsize(a)[1:]))
def cc(a):return cc3d.connected_components(a,connectivity=6,out_dtype=np.uint32)
def measure(a,tag,sm):
 q=graph(a);v=gsize(a);return stats(q,v>0,tag,*sm)
def conf(a,b,d):
 v=gsize(a);s=np.zeros(len(v));mx=np.zeros(len(v))
 for t,bb,dd in zip(a,b,d):
  non=t!=0
  if non.any():
   j=t[non]
   s+=np.bincount(j,weights=bb[non],minlength=len(v));np.maximum.at(mx,j,dd[non])
 return ~((v<K)&(s<.75*v)&(mx<.35))
def one(q):
 global gt,ok,K,total
 import core,gc
 m,k=q;path,ref=location(m,k)
 name=m+'_'+k;z=X/'rows'/(name+'.json')
 if z.is_file():return
 start=time.time()
 try:
  while int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])<1024**2*96:time.sleep(15)
  print('start',name,os.getpid(),time.ctime(),flush=True)
  old=read(ref);r=read(path/'ready')
  assert [v['volume'] for v in old]==['V0','V15']
  assert r['model']==m and r['case']==k and r['variant']=='unit'
  sp=spacing(k);K=math.ceil(15e6/sp.prod())
  gt,ok=core.gt(k);total=old[0]['GT']
  b,c,d=[np.load(path/f'{i}.npy',mmap_mode='r') for i in range(3)]
  assert b.shape==c.shape==d.shape==gt.shape==ok.shape and [stamp(a) for a in (b,c,d)]==r['sha']
  fg=b>.50
  seeds,n=nd.label((b>.85)&(c<.50)&(d>.25),np.ones((3,3,3)),output=np.int32)
  raw=seeds.copy()
  drop(seeds,20);seeds[~fg]=0
  mark=stamp(seeds)
  assert all(v['marker']==mark and v['seedCC']==n and v['K']==K for v in old)
  sm=seedinfo(seeds)
  water=bounded_bcd(d,seeds,fg)
  p=cc(water)
  g=graph(p);vs=gsize(p)
  rows=[]
  cuts=[1,64]+[math.ceil(t*1e6/sp.prod()) for t in [1,3,5,10,15]]
  for label,cut in zip(A,cuts):
   rows.append(dict(stats(g,vs>=cut,label,*sm),cutoff_vox=cut))
  fields='PQ mSA Dice small TP FP FN GT bgFP merge split shared'.split()
  diffs=[(a['variant'],f,a[f],h[f]) for a,h in zip([rows[0],rows[-1]],old) for f in fields if a[f]!=h[f]]
  assert not diffs,diffs
  del p,seeds
  drop(water,64)
  p=cc(water);del water
  h=graph(p)
  b1=stats(h,gsize(p)>0,'B1',*sm)
  b3=stats(h,conf(p,b,d),'B3',*sm)
  del p,h
  print('anchored',name,int(time.time()-start),flush=True)
  sm0=seedinfo(raw)
  b0=measure(cc(bounded_bcd(d,raw,fg)),'B0',sm0)
  del raw,fg
  s2,_=nd.label((b>.95)&(c<.50),np.ones((3,3,3)),output=np.int32)
  drop(s2,20);s2[b<=.6]=0
  sm2=seedinfo(s2)
  v=bounded_bcd(b,s2,b>.60)
  del s2
  drop(v,64)
  b2=measure(cc(v),'B2',sm2)
  del v
  rows.extend([b0,b1,b2,b3])
  assert len(rows)==11 and all(i['GT']==total for i in rows)
  dump(z,dict(model=m,case=k,marker=mark,elapsed=time.time()-start,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,anchor=True,rows=rows))
  print('DONE',name,int(time.time()-start),flush=True)
 except Exception:
  err=traceback.format_exc()
  print(name,err,flush=True)
  dump(X/'errors'/(name+'_'+str(time.time_ns())+'.json'),dict(error=err))
 finally:
  gt=ok=None;gc.collect()
if __name__=='__main__':
 lock=(X/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for t in ('rows','errors'):(X/t).mkdir(exist_ok=True)
 jobs0=[];manifest=[]
 for m in models:
  for k in V:
   p,l=location(m,k);r=read(p/'ready')
   assert all((p/f'{j}.npy').is_file() for j in range(3)) and l.exists()
   assert (m,k)==(r['model'],r['case'])
   manifest.append(dict(model=m,case=k,cache=str(p),files=sorted(a.name for a in p.iterdir()),BCD_sha=r['sha'],ref=str(l),refsha=sha(l),spacing=spacing(k).tolist()))
   jobs0.append((m,k))
 assert len(set(jobs0))==88
 table(X/'inputs.csv',manifest)
 print('PRECHECK PASS',len(jobs0),time.ctime())
 jobs0=sorted(jobs0,key=lambda q:-np.prod(np.load(location(*q)[0]/'0.npy',mmap_mode='r').shape))
 if sys.argv[1]=='smoke':one(('IB-16',V[-1]))
 else:
  with ProcessPoolExecutor(7) as pool:list(pool.map(one,jobs0,chunksize=1))
 print('end',len(list((X/'rows').glob('*.json'))),time.ctime())
