from base8 import *
import traceback,resource,cc3d,inspect,core,gc
assert not os.getenv('CUDA_VISIBLE_DEVICES')
S=Path(os.environ['u'])/'diag_r10_postproc_seal_1229'
P=S.parent/'diag_r10_postproc_mitoem2_1229'
s=(P/'run.py').read_text()
exec(s[s.index("src=(U/"):s.index('assert os.environ')])
exec(s[s.index('def stamp'):s.index('def one(q)')])
W=Path(os.environ['w']);Q=Path(os.environ['b'])
old={};sealed={}
for r in csv.DictReader((W/'validation/per_case.csv').open()):
 if r['case'] in V:old[r['model'],r['case'],r['volume']]=r
for r in csv.DictReader((S/'seal_by_volume.csv').open()):
 if r['case'] in V and r['variant']=='C2b':sealed[r['model'],r['case']]=r
def saved(m,k):
 rows=[]
 for v in ['V0','C2b','V15']:
  if v=='C2b':
   r=sealed[m,k]
   q=dict(PQ=float(r['PQ3D']),merge=int(r['Merge']),split=int(r['Split']),small=float(r['Stem_small_recall']) if 'stem_' in k else None)
  else:
   r=old[m,k,v]
   q=dict(PQ=float(r['PQ']),merge=int(r['merge']),split=int(r['split']),small=float(r['small']) if 'stem_' in k else None)
  rows.append(dict(model=m,case=k,source=k.split('_')[0],variant=v,origin='archive',**q,**{i:float(r[i]) for i in ('Dice','shared','mSA')},**{i:int(r[i]) for i in ('TP','FP','FN','bgFP')}))
 return rows
def decode(m,k):
 global gt,ok,K,total
 t=time.time()
 base=Y if m in jobs else Q if m.startswith('PH-') else W
 p=base/'cache'/(m+'_'+k); r=read(p/'ready')
 assert k in V and r['case']==k and r['model']==m and r['variant']=='unit'
 gt,ok=core.gt(k)
 K=math.ceil(15e6/spacing(k).prod())
 total=int(np.count_nonzero(np.unique(gt[ok])))
 b,c,d=[np.load(p/f'{i}.npy',mmap_mode='r') for i in range(3)]
 assert b.shape==c.shape==d.shape==gt.shape==ok.shape and [stamp(a) for a in (b,c,d)]==r['sha']
 fg=b>.50
 seeds,n=nd.label((b>.85)&(c<.50)&(d>.25),np.ones((3,3,3)),output=np.int32)
 drop(seeds,20);seeds[~fg]=0
 sm=seedinfo(seeds)
 marker=stamp(seeds)
 water=bounded_bcd(d,seeds,fg)
 del seeds,fg
 a=cc(water);g=graph(a);v=gsize(a)
 rows=[stats(g,v>0,'V0',*sm),stats(g,v>=K,'V15',*sm)]
 del a
 drop(water,64)
 a=cc(water);del water
 v=gsize(a);s=np.zeros(len(v))
 for t0,bb in zip(a,b):s+=np.bincount(t0.ravel(),weights=bb.ravel(),minlength=len(v))
 rows.append(stats(graph(a),(v>0)&~((v<K)&(s<.8*v)),'C2b',*sm))
 for r0 in rows:
  assert total==r0['GT']
  if m not in jobs and r0['variant']!='C2b':
   anchor=old[m,k,r0['variant']]
   for col in ['PQ','Dice','mSA','TP','FP','FN','bgFP','shared']:
    assert abs(float(anchor[col])-r0[col])<1e-10,(m,k,col,anchor[col],r0[col])
  r0.update(model=m,case=k,source=k.split('_')[0],marker=marker,sec=time.time()-t,origin='replay' if m not in jobs else 'new')
 gt=ok=None
 return rows
models=[m.split('-')[0]+'-'+s for m in jobs for s in ('15','16','17')]
def work():
 while True:
  pending=0;cnt=0
  for m in sorted(models,key=lambda m:m not in jobs):
   for k in V:
    name=m+'_'+k; dest=scorefile(m,k)
    if dest.exists():continue
    pending+=1
    if m in jobs and not (rel(m,k)/'ready').is_file():continue
    if not reserve('cpu_'+name):continue
    try:
     while int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/2**20<160:time.sleep(45)
     rows=saved(m,k) if (m,k) in sealed else decode(m,k)
     dump(dest,rows);print('OK',name,rows[0]['PQ'],time.ctime(),flush=True)
    except Exception:
     dump(Y/'status'/('err_'+name),dict(error=traceback.format_exc()));traceback.print_exc()
     return
    gc.collect();cnt+=1
  if not pending:return
  if not cnt:time.sleep(55)
if __name__=='__main__':work()
