from graph76 import *
import cc3d
import labels as lab
from collections import defaultdict
k=val[int(sys.argv[1])]
meta=next(i for i in read(D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json') if i['volume_id']==k)
g=zarr.open_group(str(B.parent/'MitoVerse_data'/meta['zarr']),mode='r')
sp=meta['spacing_zyx_nm']
assert 'mask' not in g and list(g.attrs['mitoverse']['voxel_nm'])[::-1]==sp
gt=g['mito'][:]
mask=np.load(R/'border_prews'/(k+'.npy'),mmap_mode='r')
fg,c,d,t=read(R/'bcd_internal_lock.json')['thresholds']

out=A/'R2';out.mkdir(exist_ok=True)
T=math.ceil(15000000/np.prod(sp))
valid=np.ones(gt.shape,bool)
y=np.empty(gt.shape,np.int16)
lab.build(gt.copy(),valid,y)
truth=[(gt>0),((y&8192)>0),(y&4095).astype('f')/4095]
touch=lab.outline(gt,valid)[1]
contact=set(np.unique(gt[touch]).tolist())
boxes=ndi.find_objects(gt)
def probs(name):
 return [np.load(R/'internal'/name/k/(l+'.npy'),mmap_mode='r') for l in 'bcd']
def stats(z):
 q,s,m,ln=graph(gt,z)
 # joint histogram incl background
 a=Counter()
 for g,p in zip(gt,z):
  i,n=np.unique((g.astype('i8')<<32)+p,return_counts=True)
  a.update(dict(zip(i.tolist(),n.tolist())))
 x=Counter();w=Counter()
 for i,n in a.items():x[i>>32]+=n;w[i&4294967295]+=n
 q.update(VI_split=sum(n*math.log2(x[i>>32]/n) for i,n in a.items())/gt.size,VI_merge=sum(n*math.log2(w[i&4294967295]/n) for i,n in a.items())/gt.size,contact_N=len(contact),isolated_N=len(s.gt)-len(contact),contact_FN=len(contact-ln.keys()),isolated_FN=len(s.gt.keys()-contact-ln.keys()))
 return q

import time
def edges(ids,tag):
 q,s,_,links=graph(gt,ids)
 count=Counter(p for g,p in s.overlaps)
 occ=Counter()
 for (g,p),n in s.overlaps.items():occ[p]+=n
 if tag.endswith('_2'):
  parts=cc3d.connected_components(ids,connectivity=26,out_dtype=np.uint32)
  seen=set()
  for z in range(len(ids)):
   i=parts[z]>0
   if i.any():seen.update(np.unique((ids[z][i].astype('int64')<<32)+parts[z][i]).tolist())
  split=Counter(x>>32 for x in seen)
 else:split={}
 with (out/f'{k}_{nmodel}_{tag}.csv').open('x') as f:
  w=csv.writer(f);w.writerow('gt obj W W_nm3 purity coverage bg_fraction n_gt parts matched'.split())
  for (g,p),n in s.overlaps.items():
   w.writerow([g,p,n,n*np.prod(sp),n/s.pred[p],n/s.gt[g],1-occ[p]/s.pred[p],count[p],split.get(p,''),int(links.get(g)==p)])
 return dict(seed_count=len(s.pred),shared_seed_instances=sum(i>1 for i in count.values()),exclusive_seed_instances=sum(i==1 for i in count.values()),background_seeds=len(s.pred)-len(count))
for nmodel in map(int,sys.argv[2:]):
 b,e,h=probs(models[nmodel])
 support=(b>t)&~mask
 for flag,sd in [(0,h),(1,truth[2])]:
  seeds=ndi.label((b>fg)&~mask&(e<c)&(sd>d),structure=np.ones((3,3,3)),output=np.int32)[0]
  if not flag:edges(seeds,'W_0')
  drop(seeds,20)
  if not flag:edges(seeds,'W_1')
  seeds[~support]=0
  info=edges(seeds,'G_2' if flag else 'W_2')
  for terrain in [0,1]:
   tag=f'T{flag}{terrain}'
   if flag==terrain:
    q=read(A/'seed76'/f'{k}_{nmodel}_O00{flag}.json')
    if flag==0:
     old=read(A/(models[nmodel]+'_'+k+'.json'))
     assert abs(q['PQ3D']-old['PQ3D'])<1e-7
   else:
    z=cc3d.connected_components(bounded_bcd(truth[2] if terrain else h,seeds,support),connectivity=6,out_dtype=np.uint32)
    drop(z,T);q=stats(z);del z
   q.update(info,arm=tag,volume=k,model=models[nmodel],seedGT=flag,terrainGT=terrain,reused=flag==terrain)
   dump(out/f'{k}_{nmodel}_{tag}.json',q)
   print(k,nmodel,tag,q['PQ3D'],flush=True)
  del seeds

