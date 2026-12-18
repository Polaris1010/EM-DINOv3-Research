"""Internal volume diagnostic. No GT is opened until adaptation and scoring inputs are frozen."""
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

import heads_decode as hd
net.requires_grad_(False)
k=split['val'][int(sys.argv[2])]
tot=np.zeros((2,4),dtype=np.int64)
with torch.inference_mode():
    start=time.perf_counter()
    x,g,_=sample(k,8)
    score,pol,c=min((objective(x*a*b)[1].item(),a,b) for a in [1,-1] for b in [.8,1,1.2])
    calibration=time.perf_counter()-start
    print('locked',k,pol,c,calibration)
    (out/'locked.json').write_text(json.dumps(dict(volume=k,pol=pol,contrast=c,score=score,seconds=calibration)))
    with (out/'planes.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['z','arm','tp','fp','fn','tn'])
        for z in range(g['img'].shape[0]):
            im=np.asarray(g['img'][z])
            assert im.dtype==np.uint8
            orig=hd.predict(net,im,'cellpose')[0]>.5
            adapted=hd.predict(net,(im.astype(np.float32)-127.5)*pol*c+127.5,'cellpose')[0]>.5
            valid=g['mask'][z]!=0 if 'mask' in g else np.ones_like(im,bool)
            gt=g['mito'][z]>0
            for i,m in enumerate([orig,adapted]):
                a=np.bincount((gt[valid].astype(np.int8)*2+m[valid]),minlength=4)[[3,1,2,0]]
                tot[i]+=a
                w.writerow([z,i,*a])
            if z%20==0:
                f.flush()
                print(z,time.perf_counter()-start)
    with (out/'volume.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('volume arm planes polarity contrast TP FP FN TN Dice IoU Precision Recall'.split())
        for i,(a,b,d,e) in enumerate(tot):
            w.writerow([k,'T'+str(i),z+1,pol if i else 1,c if i else 1,a,b,d,e,2*a/(2*a+b+d),a/(a+b+d),a/max(1,a+b),a/max(1,a+d)])
    (out/'DONE.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,peak_gib=torch.cuda.max_memory_reserved()/2**30)))
    print('DONE',k,tot)
