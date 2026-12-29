from base import *
import fcntl,subprocess
uid='GPU-794aaaef-6c72-f6ac-b6d0-a07ba3f76364'
lk=(env('r').parent/(uid+'.lck')).open()
fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not subprocess.check_output(['nvidia-smi','-i',uid,'--query-compute-apps=pid','--format=csv,noheader']).strip()
os.environ['CUDA_VISIBLE_DEVICES']=uid
sys.path.insert(0,os.getcwd())
from real_fusion import RealGeometry,load_enc,base as cnnbase,torch,B
sys.path.append(str(B/'frontier_baselines_20261202/envs/nnunet/lib/python3.11/site-packages'))
torch.set_num_threads(1)
rows=[]
def hook(m,inp,out):
 tokens,skips,*_=inp
 for i,t in enumerate(tokens):
  a=t.flatten(0,2)
  n=a.norm(dim=-1)
  rows.append(dict(case=k,patch=frac,sha=sha,model=j,layer=[5,11,17,23][i],mean=n.mean().item(),std=n.std().item(),p95=torch.quantile(n,.95).item(),variance=a.var(0).mean().item(),cnn='',ratio='',gate=''))
 for i,s in enumerate(skips):
  a=out[i]-s
  n=a.norm(dim=1)
  b=s.norm(dim=1).mean().item()
  rows.append(dict(case=k,patch=frac,sha=sha,model=j,layer=i+2,mean=n.mean().item(),std=n.std().item(),p95=torch.quantile(n,.95).item(),variance=a.var((0,2,3,4)).mean().item(),cnn=b,ratio=n.mean().item()/b,gate=m.gates[i].item()))
for j in range(2):
 out=U/('feat'+str(j))
 out.mkdir(exist_ok=True)
 cnn=cnnbase()
 cnn.decoder.deep_supervision=False
 model=RealGeometry(cnn,load_enc(['P0','Clean-C0_100k'][j],out))
 state=torch.load(env('hz'[j==0])/models[j]/'iteration_10000.pth',map_location='cpu',weights_only=False)['network_weights']
 model.load_state_dict(state,strict=True)
 model.eval()
 model.fusion.register_forward_hook(hook)
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  for k in V:
   v=np.load(env('r')/'prepared/Dataset962_BCFull/nnUNetPlans_3d_fullres'/(k+'.npy'),mmap_mode='r')[0]
   for frac in [.25,.5,.75]:
    x=v[tuple(slice(int(max(n-q,0)*frac),int(max(n-q,0)*frac)+q) for n,q in zip(v.shape,[80,160,192]))]
    x=np.pad(x,[(a//2,a-a//2) for a in np.array([80,160,192])-x.shape])
    sha=hashlib.sha256(x.tobytes()).hexdigest()
    model(torch.from_numpy(x).float()[None,None].cuda())
   print(k,j)
 del model,cnn,state
table(U/'feature.csv',rows)
