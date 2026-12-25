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

for name in sys.argv[2:]:
 root=A.parent/'v75' if name.startswith(('G','S')) else out
 path=root/name/k
 assert (path/'READY').exists()
 b,e,h=[np.load(path/(ch+'.npy'),mmap_mode='r') for ch in 'bcd']
 for key in ['raw','border']:
  dst=out/f'{name}_{k}_{key}.json'
  if dst.exists():continue
  bk=b.copy()
  if key=='border':bk[mask]=0
  z,extra=reconstruct([bk,e,h],(fg,c,d,t),sp)
  q=stats(z)
  if key=='raw' and root!=out:assert abs(q['PQ3D']-read(root/(name+'_'+k+'.json'))['PQ3D'])<1e-7
  q.update(model=name,volume=k,preprocessing=key);dump(dst,q)
  print(name,k,key,q['PQ3D'],flush=True)
  del z,bk

