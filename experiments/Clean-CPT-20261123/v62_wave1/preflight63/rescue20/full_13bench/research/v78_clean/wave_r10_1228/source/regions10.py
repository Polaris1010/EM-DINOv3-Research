from base8 import *
from plan import stamp,mem
import ast
Q=Path(os.environ['b'])
A=Y/'attribution'
old=[t+'-'+s for t in ('H','HM','PH','PHM') for s in ['15','16']]
def route(m,k):
 assert k in V and m in jobs+old
 return (E if m=='H-15' else Q if m in old else Y)/'cache'/(m+'_'+k)
def attrs(m,k,v):
 assert k in V and m in jobs+old and v in ('V0','V15')
 return list(csv.DictReader(((Q if m in old else Y)/'attribution'/f'{m}_{k}_{v}.csv').open()))
def prepare(k):
 assert k in V
 dst=A/(k+'.npz')
 if dst.exists():return
 a,ok=gt(k)
 a=a.astype(np.int32);a[~ok]=0
 xy=np.zeros_like(ok);zz=xy.copy()
 pairs=set()
 labels=(B/'labels.py').read_text()
 exec(labels[labels.index('def outline'):labels.index('def case(')],globals())
 for axis in range(3):
  target=zz if axis==0 else xy
  left,right=[tuple(slice(*p) if i==axis else slice(None) for i in range(3)) for p in [(None,-1),(1,None)]]
  l,h=a[left],a[right];f=(l!=h)&(l>0)&(h>0)
  target[left]|=f;target[right]|=f
  edges=np.unique((np.minimum(l[f],h[f]).astype('i8')<<32)+np.maximum(l[f],h[f]))
  pairs.update((int(j>>32),int(j&4294967295)) for j in edges)
 packed=np.zeros_like(a,dtype='i2')
 build(a,ok,packed)
 assert not (packed[xy|zz]&4095).any()
 # Use packed target on the native diagnostic grid. Only the IDs and ROI enter this step.
 tmp=dst.with_suffix('.tmp.npz')
 np.savez_compressed(tmp,d=packed&4095,x=xy,z=zz,pairs=np.array(sorted(pairs),dtype=np.int64).reshape(-1,2))
 tmp.replace(dst)
def regions(k,ms):
 prepare(k)
 gt0,v=gt(k);gt0=gt0.astype('i4');gt0[~v]=0
 with np.load(A/(k+'.npz')) as z:x,z0,t=z['x'],z['z'],z['d'].astype('f4')/4095
 core=t>.5;touch=x|z0;bg=(gt0==0)&v
 boxes=nd.find_objects(gt0)
 for m in ms:
  dst=A/(m+'_'+k+'.regions')
  if dst.exists():continue
  p=route(m,k)
  if not (p/'ready').exists():
   if m in old:dump(dst,[dict(model=m,case=k,region='NA',reason='no historical probability')])
   continue
  rec=read(p/'ready');assert rec['case']==k and rec['model']==m
  b,c,d=[np.load(p/f'{j}.npy',mmap_mode='r') for j in range(3)]
  assert all(u.shape==gt0.shape for u in (b,c,d)) and list(map(stamp,(b,c,d)))==rec['sha']
  cand=(b>.85)&(c<.50);passed=d>.25
  shared={int(row['id']) for row in attrs(m,k,'V0') if int(row['other'])}
  sf=next(row['bgFP'] for row in read((Q if m in old else Y)/'score'/f'{m}_{k}.json') if row['volume']=='V0')
  rows=[]
  def part(label,mask):
   if mask is None:
    rows.append(dict(model=m,case=k,region=label,reason='reference absent'));return
   n=int(mask.sum())
   diff=d[mask]-t[mask]
   row=dict(model=m,case=k,source=k.split('_')[0],region=label,n=n,vol_nm3=n*float(np.prod(spacing(k))),Dpass=rate(int(np.count_nonzero(passed&mask)),n),BCD=rate(int(np.count_nonzero(cand&passed&mask)),n),bias=float(diff.mean(dtype='f8')) if n else None,MAE=float(np.abs(diff).mean(dtype='f8')) if n else None,under=rate(int((diff<0).sum()),n),bgFP=sf)
   if label.startswith('contact'):
    ids=set(map(int,np.unique(gt0[mask])))
    row.update(shared=rate(len(shared&ids),len(ids)),gt=len(ids))
   if label=='core_gt>.50':
    nums=[]
    for i,box in enumerate(boxes,1):
     if box is None:continue
     loc=(gt0[box]==i)&mask[box]
     if loc.any():nums.append(nd.label(loc&cand[box]&passed[box],np.ones((3,3,3)))[1])
    row.update(with_core=len(nums),no_core_candidate=nums.count(0),fragmented=sum(j>1 for j in nums))
   rows.append(row)
  part('background',bg)

  part('self_B>.5',bg&(b>.5))
  def ref(g):
   f=route(g+m[-3:],k)/'0.npy'
   return bg&(np.load(f,mmap_mode='r')>.5) if f.exists() else None
  h,ph=ref('H'),ref('PH')
  part('H_B>.5',h);part('H_PH_union',None if h is None or ph is None else h|ph)
  part('contact_all',touch);part('contact_XY',x);part('contact_Z',z0);part('core_gt>.50',core);part('train_core>=.50',t>=.50)
  dump(dst,rows)
  print(m,k,time.ctime(),flush=True)
if __name__=='__main__':
 for k in V:
  while mem()<145:time.sleep(45)
  regions(k,old if sys.argv[1]=='old' else jobs)

