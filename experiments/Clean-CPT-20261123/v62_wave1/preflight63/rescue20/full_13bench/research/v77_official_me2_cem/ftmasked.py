import os,sys,json,time,threading,random,hashlib
from pathlib import Path
X=Path(__file__).resolve().parent;B=Path.cwd().parents[3]
Y=X.parents[1]/'benchmark'/X.name
sys.path.append(str(B.parent/'envs/meddinov3/lib/python3.11/site-packages'))
import torch,tifffile,numpy as np
from empanada.losses import PanopticLoss
from empanada.data.utils import heatmap_and_offsets
ck=B/'mv4_official_mitonet_20261014/assets/MitoNet_v1.pth'
spec=next(r for r in json.loads((B/'mb1_official_benchmark_20261015/MB1_protocol.json').read_text())['runs'] if r['model']=='Official-MitoNet-v1')
assert ck==Path(spec['checkpoint_path']) and hashlib.sha256(ck.read_bytes()).hexdigest()==spec['checkpoint_sha256']
torch.set_num_threads(2);torch.manual_seed(20261015)
net=torch.jit.load(str(ck),map_location='cpu').cuda().train()
for p in net.parameters():p.requires_grad_(True)
loss=PanopticLoss().cuda()
def targets(m):
 h,o=heatmap_and_offsets(m,6)
 return dict(valid=torch.ones_like(m,dtype=torch.bool),sem=(m>0).float(),ctr_hmp=h,offsets=o)
def update(data):
 im,t=data
 out=net(im.cuda())
 from empanada.models.point_rend import point_sample
 import torch.nn.functional as F
 t={k:v.cuda()for k,v in t.items()}
 v=t['valid'][:,None];sem=t['sem'][:,None]
 ce=F.binary_cross_entropy_with_logits(out['sem_logits'],sem,reduction='none')[v]
 ce=ce.topk(max(1,int(ce.numel()*.2))).values.mean()
 mse=(out['ctr_hmp']-t['ctr_hmp']).square()[v].mean()
 l1=loss.l1_loss(out['offsets'],t['offsets'],sem>0)
 def sample(a):return point_sample(a.float(),out['point_coords'],mode='nearest',align_corners=False)
 pr=F.binary_cross_entropy_with_logits(out['sem_points'],sample(sem),reduction='none')[sample(v)>.5].mean()
 l=ce+200*mse+.01*l1+pr
 parts=dict(loss=float(l.detach()),CE=ce.item(),MSE=mse.item(),L1=l1.item(),PR=pr.item())
 l.backward()
 norm=torch.nn.utils.clip_grad_norm_(net.parameters(),10,error_if_nonfinite=True)
 assert torch.isfinite(l) and norm>0
 return parts,float(norm)
print('API checking',flush=True)
if 'check' in sys.argv:
 m=torch.zeros(256,256,dtype=torch.int32);m[60:112,30:80]=1
 print(update(torch.utils.data.default_collate([(torch.randn(1,256,256),targets(m))]*2)))
 print('no gradient',[s for s,p in net.named_parameters()if p.grad is None][:10])
 sys.exit()
fold=json.loads((X/'DATA_MANIFEST.json').read_text())['fold']
while not (X/'TIFS_READY').exists():threading.Event().wait(30)
def crop(dir,rng):
 for attempt in range(400):
  z=rng.randrange(dir[1]);d=dir[0];f=f'slice_{z:04}.tif'
  a=tifffile.memmap(d/'images'/f,mode='r')
  h,w=a.shape
  y=rng.randint(0,h-256);x=rng.randint(0,w-256)
  sl=np.s_[y:y+256,x:x+256]
  valid=d/'valid'/f
  v=np.ones((256,256),bool)
  if valid.exists():
   vv=tifffile.memmap(valid,mode='r')
   if not vv[sl].any():continue
   if 'pyra' in d.name and not vv[sl].all():continue
   v=vv[sl].astype(bool)
  b=tifffile.memmap(d/'masks'/f,mode='r')[sl].astype('i4')
  a=a[sl].astype('f4')
  if rng.random()<.5:b=b[::-1];a=a[::-1];v=v[::-1]
  if rng.random()<.5:b=b[:,::-1];a=a[:,::-1];v=v[:,::-1]
  t=targets(torch.from_numpy(b.copy()));t["valid"]=torch.from_numpy(v.copy())
  return torch.from_numpy(((a/255.-.57571)/.12765)[None].copy()),t
 raise RuntimeError(dir)
def paths(s):
 dirs=[X/'tifs'/s/k for k in fold[s]]
 return [(d,len(list((d/'images').glob('*.tif'))))for d in dirs]
train=paths('train');val=paths('val')
class Samples(torch.utils.data.Dataset):
 def __len__(self):return 32000
 def __getitem__(self,i):
  r=random.Random(20261015+i)
  return crop(r.choice(train),r)
dl=torch.utils.data.DataLoader(Samples(),batch_size=16,num_workers=3,prefetch_factor=2)
opt=torch.optim.AdamW(net.parameters(),lr=.003)
best=-1
for i,batch in enumerate(dl,1):
 opt.zero_grad(set_to_none=True)
 parts,norm=update(batch)
 if i==1:
  missing=[k for k,p in net.named_parameters()if p.grad is None]
  print('missing gradients',missing);assert not missing
 opt.step()
 print(i,parts,norm)
 if i%200==0:
  net.eval();scores=[]
  with torch.no_grad():
   for j,d in enumerate(val):
    r=random.Random(100+j)
    a,b=torch.utils.data.default_collate([crop(d,r)for _ in range(16)])
    mask=net(a.cuda())['sem_logits'][:,0].cpu()>0;gt=b['sem']>0
    mask &= b['valid'];assert mask.shape==gt.shape
    scores.append(float(2*(mask&gt).sum()/(mask.sum()+gt.sum()).clamp_min(1)))
  print('VAL',i,scores,np.mean(scores))
  if np.mean(scores)>best:
   net.save(str(X/'ft_pending.pt'));(X/'ft_pending.pt').replace(X/'ft_best.pt');best=np.mean(scores)
  if i==2000:net.save(str(X/'ft_2000.pt'))
  net.train()
assert i==2000
(X/'FT_READY').touch()
