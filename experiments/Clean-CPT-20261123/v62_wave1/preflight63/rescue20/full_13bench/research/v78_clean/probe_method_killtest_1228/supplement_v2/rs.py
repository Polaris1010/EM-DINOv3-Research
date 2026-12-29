from interfaces_cpu import *
from cd_cpu import outline
import pickle
r=W.parents[2]/'v77_official_me2_cem/official_retry1/prepared/Dataset962_BCFull/nnUNetPlans_3d_fullres'
def compare(c):
 g,ok=gt(c)
 if ok is None:ok=np.ones(g.shape,bool)
 z=np.load(r/(c+'_seg.npy'),mmap_mode='r')[0]
 bbox=pickle.load(open(r/(c+'.pkl'),'rb'))['bbox_used_for_cropping']
 coord=[a+np.minimum(b-a-1,((np.arange(n)+.5)*(b-a)/n).astype(int)) for (a,b),n in zip(bbox,z.shape)]
 def pairs(a):
  out=set()
  for ax in range(3):
   u=np.moveaxis(a,ax,0);v=u[:-1];w=u[1:]
   k=(v!=w)&(v>0)&(w>0)
   out.update(zip(v[k].tolist(),w[k].tolist()))
  return {tuple(sorted(e)) for e in out}
 was={tuple(map(int,k[1:].split('_'))) for k in np.load(D/(c+'.geo.npz')).files if k.startswith('p')}
 after=set();orig=pos=miss=0
 for i in range(0,len(z),12):
  sl=slice(max(0,i-1),i+13);q=np.ix_(coord[0][sl],*coord[1:])
  h=g[q];valid=ok[q];after.update(pairs(h))
  rim,ct=outline(h,valid);a=int(i>0)
  sub=slice(a,a+12)
  real=(z[i:i+12]&8192)>0
  orig+=real.sum();pos+=ct[sub].sum();miss+=(real!=rim[sub]).sum()
 x=dict(case=c,before=len(was),after=len(after),lost=len(was-after),new=len(after-was),C_vox=orig,touch=pos,mismatch=miss,lost_pairs=str(sorted(was-after)))
 print(c,x,flush=True);return x
with ProcessPoolExecutor(5) as pool:save('resampling.csv',list(pool.map(compare,V)))

