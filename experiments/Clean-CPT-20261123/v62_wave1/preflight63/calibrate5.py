"""Internal volume diagnostic. No GT is opened until adaptation and scoring inputs are frozen."""
import torch,sys,csv,json,time,hashlib
from pathlib import Path
import numpy as np,zarr
import torch.nn.functional as F
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(D))
B=D.parents[2]
W=B/'clean_cpt_20261123/eval_wave1_seed20261014'
sys.path.insert(0,str(W))
import wave_train_v1 as wave
name=sys.argv[2]
out=D/"preflight63"/sys.argv[1]
out.mkdir()
wave.ROOT=out
torch.cuda.set_per_process_memory_fraction(.4)
_,build,_,cfg=wave.configure(name,'cellpose')
net,_=build('cellpose')
ck=W/'runs'/name/'cellpose'
p=ck/'best.pt'
assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((ck/'trained.json').read_text())['weights_sha256']
state=torch.load(p,map_location='cpu',weights_only=True)
net.head.load_state_dict(state,strict=True)
net.eval().requires_grad_(False)
split=json.loads((D.parent/'stage2_routeA_screen_20261215/splits_final.json').read_text())[0]
paths={x['volume_id']:x['zarr'] for x in json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text()) if x['volume_id'] in split['train']+split['val']}

keys=['openorganelle_jrc_mus-kidney_recon-1_test0','han24_pos2','jiang25_vol2','muller21_high_c1','kunduri22_train02']
assert all(k in paths for k in keys)
def sample(k,depth):
    g=zarr.open_group(str(B.parent/'MitoVerse_data'/paths[k]),mode='r')
    z,h,w=g['img'].shape
    ss=[np.s_[i,h//2-128:h//2+128,w//2-128:w//2+128] for i in np.linspace(0,z-1,depth+2,dtype=int)[1:-1]]
    x=torch.tensor(np.stack([g['img'][s] for s in ss]),device='cuda').float()[:,None]
    return (x/255-.5)/.25,g,ss
def prob(x):return net(x)[:,0].float().sigmoid()
def entropy(q):
    q=q.clamp(1e-6,1-1e-6)
    return -(q*q.log()+(1-q)*(1-q).log()).mean()
def objective(x):
    q=prob(x)
    return q,(q-prob(x.flip(-1)).flip(-1)).abs().mean()+.1*(q.mean()-prior).abs()
with torch.no_grad():
    prior=torch.stack([prob(sample(k,2)[0]).mean() for k in split['train']]).mean()
print('prior',prior.item())


# T0 identity, T1a polarity, T1b contrast, T1c both. No labels accessed.
with torch.inference_mode(),(out/'choices.csv').open('x',newline='') as f:
 w=csv.writer(f);w.writerow('volume arm pol contrast objective mean_fg entropy prior nominal_normal_inversion'.split())
 for k in keys:
    x,_,_=sample(k,8)
    cache={}
    for a in (1,-1):
        for b in (1.,.8,1.2):
            q,s=objective(x*a*b)
            cache[a,b]=float(s),float(q.mean()),float(entropy(q))
    for arm in ('T0','T1a','T1b','T1c'):
        choices=[p for p in cache if (arm in ('T1a','T1c') or p[0]==1) and (arm in ('T1b','T1c') or p[1]==1)]
        a,b=min(choices,key=lambda p:cache[p][0])
        w.writerow([k,arm,a,b,*cache[a,b],float(prior),int(a==-1 and k!='muller21_high_c1')])
        f.flush()
    print(k,cache)
(out/'DONE').touch()
