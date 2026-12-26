import os,sys,fcntl,subprocess as sp
from pathlib import Path
d=Path(__file__).parent
sys.path[:0]=[str(d.parent),os.getcwd()]
from data78 import *
assert os.uname().nodename=='mira-4090-7'
uid='GPU-794aaaef-6c72-f6ac-b6d0-a07ba3f76364'
lock=(Path(os.environ['r']).parent/(uid+'.lck')).open()
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def query(q):return sp.check_output(['nvidia-smi','-i','2',q,'--format=csv,noheader,nounits'],text=True).strip()
assert query('--query-gpu=uuid')==uid and int(query('--query-gpu=memory.used'))<200 and not query('--query-compute-apps=pid')
os.environ['CUDA_VISIBLE_DEVICES']=uid
from real_fusion import load_enc,torch,F
torch.cuda.set_per_process_memory_fraction(.42)
nets=[load_enc(j,d) for j in ('P0','Clean-C0_100k')]
@torch.inference_mode()
def extract(batch):
 x=torch.as_tensor(np.stack(batch),device='cuda',dtype=torch.float32).reshape(-1,1,160,192).repeat(1,3,1,1)
 with torch.autocast('cuda',dtype=torch.bfloat16):
  return [F.normalize(n.get_intermediate_layers(x,n=[23])[0].float(),dim=-1).reshape(-1,4,10,12,1024).cpu().numpy() for n in nets]
def sample(key):
 gt=ts.load24(key,'instances')
 ok=ts.load24(key,'mask')
 root=Path(os.environ['t'])/'prep'/key
 x=np.load(root/'x.npy',mmap_mode='r')
 props=json.load(open(root/'props.json'))
 start=np.array(props['bbox_used_for_cropping'])[:,0]
 ratio=np.array(x.shape)/np.array(props['shape_after_cropping_and_before_resampling'])
 rng=np.random.default_rng(20261015)
 picks={}
 for z in range(gt.shape[0]):
  a=gt[z]
  for ax in range(3):
   if ax==0 and z+1==len(gt):continue
   l,r=(a,gt[z+1]) if ax==0 else ((a[:-1],a[1:]) if ax==1 else (a[:,:-1],a[:,1:]))
   take=(l>0)&(r>0)&(l!=r)
   if not take.any():continue
   yy,xx=np.nonzero(take)
   for q in rng.choice(len(yy),min(len(yy),64),replace=False):
    p=np.array([z,yy[q],xx[q]])
    unit=np.eye(3,dtype=int)[ax]
    if ok is not None and (not ok[tuple(p)] or not ok[tuple(p+unit)]):continue
    left,right=int(l[yy[q],xx[q]]),int(r[yy[q],xx[q]])
    sig=(ax,min(left,right),max(left,right))
    center=np.rint((p+.5+.5*unit-start)*ratio-.5).astype(int)
    base=center-[0,88,104]
    if ax:base[ax]+=8
    if min(base)<0 or base[1]+160>x.shape[1] or base[2]+192>x.shape[2]:continue
    loc=np.tile(center.astype(float),(4,1))
    loc[:,1:]=base[1:]+[87.5,103.5]
    if ax:loc[:,ax]+=np.array([-32,-16,0,16])
    else:loc[:,0]=np.rint((p[0]+np.arange(-1,3)+.5-start[0])*ratio[0]-.5)
    if loc.min()<0 or np.any(loc>=x.shape):continue
    raw=np.rint((loc+.5)/ratio-.5+start).astype(int)
    if raw.min()<0 or np.any(raw>=gt.shape):continue
    ix=tuple(raw.T)
    if ok is not None and not np.all(ok[ix]>0):continue
    if gt[ix].tolist()!=[left,left,right,right]:continue
    if not ax and len(set(np.diff(loc[:,0])))!=1:continue
    u=rng.random()
    if sig not in picks or u<picks[sig][0]:picks[sig]=(u,base,loc[:,0].astype(int),p)
 rows=[]
 batch=[];info=[]
 def emit():
  for name,f in zip(['p0','c0'],extract(batch)):
   for row,feat in zip(info,f):
    a=row['axis']
    v=feat[:,5,6] if not a else (feat[np.arange(4),[3,4,5,6],6] if a==1 else feat[np.arange(4),5,[4,5,6,7]])
    cos=(v[:-1]*v[1:]).sum(-1)
    row[name+'_cross']=float(cos[1]);row[name+'_within']=float((cos[0]+cos[2])/2)
  rows.extend(info);batch.clear();info.clear()
 for (ax,i,j),(_,base,zz,p) in sorted(picks.items()):
  _,y,x0=base
  batch.append(x[zz,y:y+160,x0:x0+192])
  info.append(dict(axis=ax,i=i,j=j,face=p.tolist()))
  if len(batch)==4:emit()
 if batch:emit()
 save(d/('cos_'+key+'.json'),rows)
 print(key,len(rows),time.ctime())
for k in keys[6:]:
 if not (d/('cos_'+k+'.json')).exists():sample(k)
