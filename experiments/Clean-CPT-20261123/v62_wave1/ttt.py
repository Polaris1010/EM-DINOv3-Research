"""Internal slice diagnostic. No GT is opened until adaptation and scoring inputs are frozen."""
import torch,sys,csv,json,time,hashlib
from pathlib import Path
import numpy as np,zarr
import torch.nn.functional as F
D=Path(__file__).resolve().parent
B=D.parents[2]
W=B/'clean_cpt_20261123/eval_wave1_seed20261014'
sys.path.insert(0,str(W))
import wave_train_v1 as wave
name='Clean-C1_100k'
out=D/sys.argv[1]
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
params=[]
for n,m in net.head.named_modules():
    if isinstance(m,torch.nn.GroupNorm):
        m.requires_grad_(True)
        params.extend(m.parameters())
        print(n)
assert params
split=json.loads((D.parent/'stage2_routeA_screen_20261215/splits_final.json').read_text())[0]
paths={x['volume_id']:x['zarr'] for x in json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text()) if x['volume_id'] in split['train']+split['val']}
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
with (out/'ttt.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow('volume,condition,method,steps,polarity,contrast,fg,entropy,dice,seconds,peak_gib,collapse,prob_change'.split(','))
    for k in split['val']:
        torch.manual_seed(20261015)
        orig,g,ss=sample(k,8)
        for cond,x in [('natural',orig),('inverted',-orig),('lowcontrast',.6*orig),('blur',F.avg_pool2d(orig,5,1,2)),('noise',orig+.15*torch.randn_like(orig)),('scale50',F.interpolate(F.interpolate(orig,128,mode='bilinear',antialias=True),256,mode='bilinear'))]:
            net.head.load_state_dict(state,strict=True)
            saved=[]
            def snap(q,arm,step,pol=1,c=1):
                q=q.detach()
                assert torch.isfinite(q).all()
                saved.append(([k,cond,arm,step,pol,c,float((q>.5).float().mean()),entropy(q).item()],q.cpu().numpy(),time.perf_counter()-t,torch.cuda.max_memory_reserved()/2**30))
            with torch.no_grad():
                t=time.perf_counter()
                snap(prob(x),'T0',0)
                t=time.perf_counter()
                _,pol,c=min((objective(x*a*b)[1].item(),a,b) for a in [1,-1] for b in [.8,1,1.2])
                snap(prob(x*pol*c),'T1',0,pol,c)
            opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=0.)
            t=time.perf_counter()
            for i in range(1,51):
                opt.zero_grad(set_to_none=True)
                q,cons=objective(x)
                loss=cons+.05*entropy(q)
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
                if i in [1,5,10,20,50]:
                    with torch.no_grad():snap(prob(x),'T2',i)
            gt=np.stack([g['mito'][s]>0 for s in ss])
            valid=np.stack([g['mask'][s]!=0 for s in ss]) if 'mask' in g else np.ones_like(gt)
            for row,q,sec,peak in saved:
                m=(q>.5)&valid
                y=gt&valid
                den=m.sum()+y.sum()
                w.writerow(row+[2*(m&y).sum()/den if den else '',sec,peak,row[6] in (0.,1.),np.abs(q-saved[0][1]).mean()])
            f.flush()
            print(k,cond,len(saved))
print('DONE')
