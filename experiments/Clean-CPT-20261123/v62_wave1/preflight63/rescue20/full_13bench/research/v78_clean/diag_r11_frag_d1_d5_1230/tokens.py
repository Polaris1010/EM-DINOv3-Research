from core import *
import torch
assert os.environ['CUDA_VISIBLE_DEVICES']=='' 
torch.set_num_threads(12)
torch.set_num_interop_threads(1)
A=Path(os.environ['out']);base=Path(os.environ['pf']).parent.parents[2]
sys.path.insert(0,str(base/'clean_cpt_20261123/eval_wave1_seed20261014'))
import wave_train_v1 as wh
p0=next(m for m in read(wh.REGISTRY/'model_registry.json')['models'] if m['id']=='P0')
sys.path.insert(0,p0['dinov3_root'])
from dinov3.models import build_model_from_cfg
from omegaconf import OmegaConf
for model in ('Clean-C0_100k','P0'):
 run,digest=wh.MODELS[model]
 ck=Path(p0['checkpoint_path']) if not run else wh.CPT/'runs'/run/'checkpoints/step000100000/teacher_backbone.pth'
 assert sha(ck)==digest
 with torch.device('meta'):
  net,dim=build_model_from_cfg(OmegaConf.load(p0['resolved_config_path']),only_teacher=True)
 state=torch.load(ck,map_location='cpu',mmap=True,weights_only=True)
 net.load_state_dict(state if not run else state['backbone'],strict=True,assign=True)
 assert dim==1024 and net.patch_size==16
 net=net.cpu().float().eval().requires_grad_(False)
 print(model,digest,time.time())
 pending=list(V)
 with torch.inference_mode():
  while pending:
   for k in pending[:]:
    dest=A/(k+'.'+model+'.npy')
    if dest.exists():pending.remove(k);continue
    if not (A/(k+'.patch.npy')).exists():continue
    inp=np.load(A/(k+'.patch.npy'))
    expected=len(read(A/(k+'.query'))['pairs'])*3
    if len(inp)!=expected:raise RuntimeError(k)
    out=[]
    for j in range(0,len(inp),16):
     x=torch.from_numpy(inp[j:j+16].astype('f'))[:,None].repeat(1,3,1,1)
     t=net.get_intermediate_layers(x,n=[23])[0]
     assert t.shape[1]==81 and torch.isfinite(t).all()
     out.append(t[:,40].clone().numpy())
    arr=np.concatenate(out) if out else np.empty((0,1024),'f')
    np.save(dest,arr);pending.remove(k)
    print('TOKEN',k,arr.shape,time.time())
   if pending:
    if not Path('/proc/1309538').exists() and all(not (A/(k+'.patch.npy')).exists() for k in pending):raise ValueError(pending)
    time.sleep(5)
 del net,state
