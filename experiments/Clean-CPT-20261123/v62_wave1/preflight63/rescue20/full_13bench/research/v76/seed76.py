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

out=A/'seed76';out.mkdir(exist_ok=True)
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
def compare(n,tag,triplet,use_gt=False):
 path=out/(k+'_'+str(n)+'_'+tag+'.json')
 if path.exists():return
 b,e,h=triplet
 ok=((truth[0] if tag.startswith('S1') else b)>t)&~mask
 seed=ndi.label((b>fg)&~mask&(e<c)&(h>d),structure=np.ones((3,3,3)),output=np.int32)[0]
 extra={}
 if tag=='O000':stages=[graph(gt,seed)]
 drop(seed,20)
 if use_gt:
  seed.fill(0);failed=frag=0
  for i,box in enumerate(boxes,1):
   if box is None:continue
   allowed=(gt[box]==i)&ok[box]
   if not allowed.any():failed+=1;continue
   frag+=ndi.label(allowed)[1]>1
   core=allowed&(truth[2][box]>d)&~truth[1][box]
   if not core.any():core=allowed
   peak=np.where(core,truth[2][box],-1).argmax()
   seed[box].flat[peak]=i
  extra.update(unplaceable=failed,disconnected=int(frag))
 if tag=='O000':
  stages.extend([graph(gt,seed),graph(gt,np.where(ok,seed,0))])
 if tag.startswith('H'):extra.update(bridges(gt,seed,k))
 z=cc3d.connected_components(bounded_bcd(h,seed,ok),connectivity=6,out_dtype=np.uint32)
 if tag=='O000':stages.append(graph(gt,z))
 drop(z,T)
 q=stats(z)
 if tag=='O000':
  assert abs(q['PQ3D']-read(A/(models[n]+'_'+k+'.json'))['PQ3D'])<1e-7
  stages.append(graph(gt,z));stage_table(n,stages)
 q.update(extra);q.update(model=models[n],volume=k,arm=tag)
 dump(path,q);print(k,n,tag,q['PQ3D'],flush=True)

def stage_table(n,stages):
 rows=[]
 for j,(_,s,_,ln) in enumerate(stages):
  G=defaultdict(set);P=defaultdict(set)
  for g,p in s.overlaps:G[g].add(p);P[p].add(g)
  for g in s.gt:
   box=boxes[g-1];sz=np.array([a.stop-a.start for a in box])*sp
   near=tuple(slice(max(0,a.start-5),a.stop+5) for a in box)
   rows.append([j,g,int(g in contact),s.gt[g],len(np.unique(gt[near][gt[near]>0]))-1,min(sz),max(sz)/min(sz),sz[0],len(G[g]),sum(len(P[p])>1 for p in G[g]),int(g in ln),';'.join(map(str,sorted(G[g])))])
 with (out/f'stages_{k}_{n}.csv').open('x') as f:
  w=csv.writer(f);w.writerow('stage gt touch vox nearby min_bbox_nm elong z_nm degree shared matched ids'.split());w.writerows(rows)
n=int(sys.argv[2]);p=probs(models[n])
if sys.argv[3]=='oracle':
 for bts in itertools.product([0,1],repeat=3):
  compare(n,'O'+''.join(map(str,bts)),[truth[j] if bts[j] else p[j] for j in range(3)])
 for a0,a1 in [(0,1),(1,0),(1,1)]:
  # GT foreground with predicted seeds keeps predicted B for marker creation
  compare(n,'S'+str(a0)+str(a1),p,bool(a1))
else:
 base=probs(models[0])
 for bits in itertools.product([0,1],repeat=3):
  compare(n,'H'+''.join(map(str,bits)),[p[j] if bits[j] else base[j] for j in range(3)])

