from base8 import *
import os,sys,math,time,csv,json,hashlib,pickle,traceback,resource,gc,ast
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import core,cc3d
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and host()=='99'
X=Path(__file__).resolve().parent
P=X.parent/'diag_r10_postproc_mitoem2_1229'
assert X.name=='diag_r10_postproc_seal_1229' and sha(P/'SHA256SUMS')==read(P/'ALL_DONE')['sha']
for l in (P/'SHA256SUMS').read_text().splitlines():
 h0,n0=l.split('  ');assert sha(P/n0)==h0
s=(P/'run.py').read_text()
exec(s[s.index("src=(U/"):s.index('assert os.environ')])
exec(s[s.index('def stamp'):s.index('def one(q)')])
arms=['IB','H','HM','PIB','ZIB']
models=[a+'-'+i for a in arms for i in ['15','16']]
manifest={}
for f in ['inputs.csv','inputs_zib.csv']:
 for t in csv.DictReader((P/f).open()):
  m,k=t['model'],t['case']
  assert m in models and k in V and (m,k) not in manifest
  r=E if m=='H-15' else Path(os.environ['b']) if m.split('-')[0] in ('H','HM') else Y
  assert Path(t['cache'])==r/'cache'/(m+'_'+k)
  manifest[m,k]=t
assert len(manifest)==110
def fn(m,k):return X/'records'/(m+'_'+k+'.pkl')
def rd(m,k):
 with fn(m,k).open('rb') as f:return pickle.load(f)
def prev(m,k):
 a=read(P/'rows'/(m+'_'+k+'.json'))
 assert a['anchor'] and (a['model'],a['case'])==(m,k)
 return {r['variant']:r for r in a['rows']}
def feature(a,b,d,ib):
 v=gsize(a);N=len(v);z0=np.full(N,len(a));z1=np.full(N,-1)
 t=np.zeros(N);mx=np.zeros(N);parts=defaultdict(list)
 for z,(sl,bb,dd) in enumerate(zip(a,b,d)):
  u=sl!=0
  if not u.any():continue
  j=sl[u];bs=bb[u];ds=dd[u]
  t+=np.bincount(j,weights=bs,minlength=N)
  np.maximum.at(mx,j,ds)
  z0[j]=np.minimum(z0[j],z);z1[j]=z
  if ib:
   order=j.argsort(kind='stable');idx=j[order]
   pos=np.r_[0,np.flatnonzero(np.diff(idx))+1,len(idx)]
   data=np.stack((bs[order],ds[order]))
   for lo,hi in zip(pos,pos[1:]):parts[int(idx[lo])].append(data[:,lo:hi])
 f=dict(size=v,bmean=t/np.maximum(v,1),bsum=t,dmax=mx,zmin=z0,zmax=z1)
 if ib:
  p=np.zeros((2,N))
  for i,l in parts.items():
   vals=np.concatenate(l,axis=1)
   assert vals.shape[1]==v[i]
   p[:,i]=np.percentile(vals,90,axis=1,overwrite_input=True)
  f.update(bp90=p[0],dp90=p[1])
 return f
def exact(row,old):
 for key in ('PQ','mSA','Dice','small','TP','FP','FN','GT','bgFP','merge','split','shared','smallN','smallTP','seedN'):
  assert old[key]==row[key],(key,row[key],old[key])
def one(pair):
 global gt,ok,K,total
 m,k=pair;t=manifest[pair];p=Path(t['cache'])
 if fn(m,k).exists():return
 try:
  while int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])<100*1024**2:time.sleep(15)
  start=time.time();print('START',m,k,os.getpid(),time.ctime())
  old=prev(m,k);total=old['V0']['GT'];r=read(p/'ready')
  assert r['model']==m and r['case']==k and r['variant']=='unit'
  b,c,d=[np.load(p/f'{j}.npy',mmap_mode='r') for j in range(3)]
  assert [stamp(a) for a in (b,c,d)]==r['sha']==ast.literal_eval(t['BCD_sha'])
  gt,ok=core.gt(k);K=math.ceil(15e6/spacing(k).prod())
  assert K==old['V15']['cutoff_vox'] and b.shape==c.shape==d.shape==gt.shape==ok.shape
  fg=b>.5
  seeds,n=nd.label((b>.85)&(c<.5)&(d>.25),np.ones((3,3,3)),output=np.int32)
  drop(seeds,20);seeds[~fg]=0
  mark=stamp(seeds)
  assert mark==read(P/'rows'/(m+'_'+k+'.json'))['marker']
  sm=seedinfo(seeds)
  w=bounded_bcd(d,seeds,fg)
  del seeds,fg,c
  a=cc(w);g=graph(a);v=gsize(a)
  for name,th in [('V0',1),('V15',K)]:exact(stats(g,v>=th,name,*sm),old[name])
  del g,v,a
  drop(w,64);a=cc(w);del w
  graph1=graph(a);f=feature(a,b,d,m.startswith('IB-'))
  exact(stats(graph1,f['size']>0,'B1',*sm),old['B1'])
  data=dict(model=m,case=k,graph=graph1,features=f,K=K,sm=sm,Z=len(a),marker=mark,predsha=stamp(a),seconds=time.time()-start,GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
  tmp=fn(m,k).with_suffix('.part')
  with tmp.open('wb') as z:pickle.dump(data,z,protocol=5)
  tmp.replace(fn(m,k))
  print('DONE',m,k,int(time.time()-start),time.ctime())
 except Exception:
  err=traceback.format_exc()
  print(pair,err)
  dump(X/'errors'/(m+k+'_'+str(time.time_ns())+'.json'),dict(error=err))
 finally:
  gt=ok=None;gc.collect()
if __name__=='__main__':
 lock=(X/'pool.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 order=[(m,k) for grp in [models[:2],models[2:]] for k in sorted(V,key=lambda k:-np.load(Path(manifest[grp[0],k]['cache'])/'0.npy',mmap_mode='r').size) for m in grp]
 print('PRECHECK',len(order),os.environ['CUDA_VISIBLE_DEVICES'])
 if 'check' in sys.argv:one(('IB-16','me2-stem_val01'))
 else:
  with ProcessPoolExecutor(8) as pool:list(pool.map(one,order,chunksize=1))
 print('END',len(list((X/'records').glob('*.pkl'))),time.ctime())
