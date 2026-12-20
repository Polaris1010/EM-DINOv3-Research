"""Wave 1 frozen Cellpose replay. Only the encoder checkpoint and output root vary."""
from pathlib import Path
import sys,os,json,torch,inspect,hashlib
here=Path(__file__).resolve().parent
tag,mode=sys.argv[1:]
arm,n=tag.rsplit('_',1)
folder=here/('w3_day' if arm in ['C01','C11'] else 'w2_b')/arm/'formal/checkpoints'/f'step{int(n):09d}'
checkpoint=folder/'teacher_backbone.pth'
meta=json.loads((folder/'COMPLETE.json').read_text())
assert meta['step']==int(n) and meta['model']==arm
out=here/'w3_day'/'matched'/tag
W=here.parents[3]/'clean_cpt_20261123/eval_wave1_seed20261014'
sys.path.insert(0,str(W))
import wave_train_v1 as wave
wave.ROOT=out
wave.MODELS[tag]=(tag,meta['teacher_sha256'])
src=inspect.getsource(wave.configure)
src=src[:src.index('    checkpoint =')]+ '    checkpoint = selected_path\n'+src[src.index('    assert train_heads.sha'):]
wave.selected_path=checkpoint
exec(src,vars(wave))
def guard():
    assert torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['CUDA_VISIBLE_DEVICES'].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(5*2**30/torch.cuda.get_device_properties(0).total_memory)
    assert torch.cuda.mem_get_info()[0]>5.5*2**30
    return int(os.environ['GPU_INDEX'])
guard()
trainer,build,run,cfg=wave.configure(tag,'cellpose')

import csv,zarr,numpy as np,time,heads_decode as hd
D=here.parent
B=D.parents[2]
net,_=build('cellpose')
p=run/'cellpose/best.pt'
assert trainer.sha(p)==wave.read(p.parent/'trained.json')['weights_sha256']
net.head.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
net.eval().requires_grad_(False)
old=list(csv.DictReader((out/'eval/volumes.csv').open()))
out=here/'rescue20'/tag
out.mkdir()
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

    a,b=min(cache,key=lambda p:cache[p][0])
    w.writerow([k,'T1c',a,b,*cache[a,b],float(prior),int(a==-1 and k!=keys[3])])
with torch.inference_mode(),(out/'scores.csv').open('x') as f:
 w=csv.writer(f);w.writerow('volume pol contrast tp fp fn baseline dice delta'.split())
 for r,c in zip(old,csv.DictReader((out/'choices.csv').open())):
    k=c['volume'];assert r['volume']==k
    pol,b=int(c['pol']),float(c['contrast'])
    g=zarr.open_group(str(B.parent/'MitoVerse_data'/paths[k]),mode='r')
    tp=fp=fn=0
    for z in range(g['img'].shape[0]):
        im=g['img'][z].astype(np.float32)
        pred=hd.predict(net,(im-127.5)*pol*b+127.5,'cellpose')[0]>.5
        gt=g['mito'][z]>0
        if 'mask' in g:
            valid=g['mask'][z]!=0
            pred&=valid;gt&=valid
        tp+=int((gt&pred).sum());fp+=int((~gt&pred).sum());fn+=int((gt&~pred).sum())
        if z%100==0:print(k,z)
    dice=2*tp/(2*tp+fp+fn)
    w.writerow([k,pol,b,tp,fp,fn,r['Dice'],dice,dice-float(r['Dice'])]);f.flush()
(out/'DONE').touch()
