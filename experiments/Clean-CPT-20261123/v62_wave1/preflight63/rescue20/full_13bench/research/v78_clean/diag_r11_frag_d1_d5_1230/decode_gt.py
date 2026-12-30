from internal11 import *
from concurrent.futures import ProcessPoolExecutor
A=Path(os.environ['out'])
refs={(z['model'],z['case'],z['variant']):z for z in csv.DictReader((Y/'internal_3seed_by_volume.csv').open()) if z['case'] in V}
arms=[m+'-'+s for s in ('16','17','15') for m in ('IB','H','HN')]
def job(key):
 m,k=key; t=time.time()
 name=m+'_'+k
 dest=A/(name+'.json')
 if dest.exists():return
 try:
  assert k in V and m in arms and not os.getenv('CUDA_VISIBLE_DEVICES')
  while int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])<125*1024**2:time.sleep(10)
  print('start',name,os.getpid(),flush=True)
  base=Y if m.endswith('-17') else E if m=='H-15' else Q if m=='H-16' else W
  folder=base/'cache'/name;r=read(folder/'ready')
  assert r['case']==k and r['model']==m and r['variant']=='unit'
  b,c,d=[np.load(folder/f'{i}.npy',mmap_mode='r') for i in range(3)]
  assert [stamp(v) for v in (b,c,d)]==r['sha']
  K=math.ceil(15e6/spacing(k).prod())
  fg=b>.50
  seeds,n=nd.label((b>.85)&(c<.50)&(d>.25),np.ones((3,3,3)),output=np.int32)
  drop(seeds,20);seeds[~fg]=0
  mark=stamp(seeds)
  water=bounded_bcd(d,seeds,fg) if seeds.max() else np.zeros_like(seeds)
  del fg
  p=cc(water)
  gt,ok=core.gt(k)
  assert b.shape==gt.shape==ok.shape
  vs=gsize(p);ws=gsize(water)
  s=VolumeScore(); sums=np.zeros(len(vs)); parent=np.zeros(len(vs),np.int64)
  for i in range(len(p)):
   s.add(gt[i],p[i],ok[i])
   z=p[i];w=z>0
   if w.any():
    parent[z[w]]=water[i][w];sums+=np.bincount(z[w],weights=b[i][w],minlength=len(vs))
  del water
  keep={'V0':vs>0,'V15':vs>=K,'C2b':(ws[parent]>=64)&~((vs<K)&(sums<.8*vs))}
  ids={};scores={}
  for v,allowed in keep.items():
   g=s.gt;pred={j:n for j,n in s.pred.items() if allowed[j]}
   h={(i,j):n for (i,j),n in s.overlaps.items() if allowed[j]}
   hit=matching(g,pred,h,50)
   tp=len(hit);pq=2*sum(u for j,u in hit.values())/(len(g)+len(pred))
   gp=Counter(i for i,j in h)
   ans=dict(PQ=pq,TP=tp,FP=len(pred)-tp,FN=len(g)-tp,split=sum(x>1 for x in gp.values()))
   ref=refs[m,k,v]
   scores[v]=ans
   for kw,vv in ans.items():assert abs(float(ref[kw])-vv)<1e-9,(kw,v,vv,ref[kw])
   ids[v]=dict(hit={int(i):int(j) for i,(j,u) in hit.items()},pred=[int(j) for j in pred])
  ix=np.flatnonzero(ok&(gt>0))
  gg=gt.ravel()[ix].astype('int32'); ind=np.argsort(gg,kind='stable');ix=ix[ind];gg=gg[ind]
  del gt,ok,ind
  f=A/(name+'.npz')
  with f.with_suffix('.temp').open('wb') as ft:
   np.savez(ft,ix=ix.astype('uint32'),gt=gg,b=b.ravel()[ix],c=c.ravel()[ix],d=d.ravel()[ix],p=p.ravel()[ix],seed=seeds.ravel()[ix])
  f.with_suffix('.temp').replace(f)
  dump(dest,dict(model=m,case=k,shape=b.shape,sha=r['sha'],marker=mark,K=K,views=ids,scores=scores,parent=parent,vol=vs,sec=time.time()-t,mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20))
  print('OK',name,round(time.time()-t),flush=True)
 except Exception:
  print('ERROR',name,traceback.format_exc(),flush=True)
 finally:gc.collect()
if __name__=='__main__':
 kk=sorted(V,key=lambda k:-np.load(Y/'cache'/('IB-17_'+k)/'0.npy',mmap_mode='r').size)
 if sys.argv[1]=='one':job(('IB-16','me2-stem_val01'))
 else:
  with ProcessPoolExecutor(int(sys.argv[1])) as ex:list(ex.map(job,[(m,k) for k in kk for m in arms]))
