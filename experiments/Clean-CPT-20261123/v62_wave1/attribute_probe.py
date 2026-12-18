"""Frozen paired diagnostics. Seeded subsample of inherited development windows."""
import csv,sys,time,hashlib,json,ast,os
from pathlib import Path
import numpy as np,torch,zarr
import torch.nn.functional as F
from interfaces import phase,intervene
D=Path(__file__).resolve().parent
B=D.parents[2]
S=D.parent/'stage2_routeA_screen_20261215'
sys.path.insert(0,str(B/'clean_cpt_20261123/eval_wave1_seed20261014'))
import wave_train_v1 as wave
model,mode,run=sys.argv[1:]
out=D/run
out.mkdir()
wave.ROOT=out
torch.cuda.set_per_process_memory_fraction(.38)
torch.manual_seed(20261015)
t=time.time()
_,build,_,cfg=wave.configure(model,'cellpose')
net,_=build('cellpose')
enc=net.enc.requires_grad_(False).eval()
assert len(enc.blocks)==24 and enc.n_storage_tokens==4 and not enc.training
print('verified',model,cfg['encoder_sha256'],enc.rope_embed.normalize_coords,os.getpid())
rows={x['volume']:x for x in csv.DictReader((D/'split_audit.csv').open())}
paths={x['volume_id']:x['zarr'] for x in json.loads((S.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text()) if x['volume_id'] in rows}
samples={k:set() for k in rows}
for x in csv.DictReader((S/'v35_warmstart/RELATION_SAMPLE_MANIFEST.csv').open()):
    samples[x['volume']].add(tuple(int(x[a]) for a in ('z','y','x')))
assert all(samples.values()),{k:len(v) for k,v in samples.items()}
spacing={k:ast.literal_eval(r['zyx_nm'])[-1] for k,r in rows.items()}
keys=sorted(rows)
ref=float(np.median([spacing[k]*256 for k in keys if rows[k]['role']=='train' for _ in range(min(12,len(samples[k])))]))
layers=[5,11,17,23]
def extract(x,fov=None):
    if fov:
        n=x.shape[-1]//16
        u=torch.arange(n,device=x.device,dtype=torch.float32)+.5
        coords=torch.stack(torch.meshgrid(u,u,indexing='ij'),-1)*fov/n
        val=phase(enc.rope_embed,n,n,coords,[ref]*2)
        hook=enc.rope_embed.register_forward_hook(lambda m,i,o:tuple(v.to(w) for v,w in zip(val,o)))
    try:
        return enc.get_intermediate_layers(x.repeat(1,3,1,1),n=layers,return_class_token=True,return_extra_tokens=True)
    finally:
        if fov:hook.remove()
def align(p):
    n=int(p.size(1)**.5)
    return F.interpolate(p.transpose(1,2).reshape(2,1024,n,n).float(),(16,16),mode='bilinear',align_corners=False).flatten(2).transpose(1,2)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,precision_score,recall_score
from sklearn.preprocessing import StandardScaler
series=[]
ids=[]
attrs=['polarity','contrast','noise','blur','scale50']
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    for j,k in enumerate(keys):
        g=zarr.open_group(str(B.parent/'MitoVerse_data'/paths[k]),mode='r')
        assert list(g.attrs.asdict()['mitoverse']['voxel_nm'])[::-1]==ast.literal_eval(rows[k]['zyx_nm'])
        points=sorted(samples[k])
        for idx in np.linspace(0,len(points)-1,min(len(points),12),dtype=int):
            z,y,x=points[idx]
            sl=np.s_[z:z+2,y:y+256,x:x+256]
            im=np.asarray(g['img'][sl])
            assert im.shape==(2,256,256) and im.dtype==np.uint8
            sha=hashlib.sha256(im.tobytes()).hexdigest()
            a=(torch.as_tensor(im,device='cuda').float()[:,None]/255-.5)/.25

            data=torch.load(D/f'v62_scale_{model}_b'/f'{k}_{idx}.pt',weights_only=True,map_location='cpu')
            assert data['sha']==sha and data['weights']==cfg['encoder_sha256'] and data['layers']==layers and data['zyx']==[z,y,x] and data['transform']=='native'
            xs=[-a,.75*a,a+.1*torch.randn_like(a),F.avg_pool2d(a,5,1,2),F.interpolate(F.interpolate(a,128,mode='bilinear',antialias=True),256,mode='bilinear')]
            features=[]
            for cond,triples in enumerate([data['features']]+[extract(v) for v in xs]):
                by_layer=[]
                for p,c,r in triples:
                    p=p.half().float(); c=c.half().float(); r=r.half().float()
                    assert p.shape==(2,256,1024)
                    local=(p.reshape(2,16,16,1024)[:,:,1:]-p.reshape(2,16,16,1024)[:,:,:-1]).abs().mean((1,2))
                    by_layer.append(torch.stack([c,r.mean(1),p.mean(1),local],0).mean(1).cpu().numpy())
                features.append(by_layer)
            series.append(features)
            ids.append(k)
        print(k,len(series),time.time()-t)
data=np.asarray(series)
assert data.shape==(168,6,4,4,1024)
ids=np.array(ids)
train=np.array([rows[k]['role']=='train' for k in ids])
assert train.sum()==144
np.savez(out/'vectors.npz',data=data,volumes=ids)
with (out/'scores.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow('model,layer,token,synthetic_task,volume,n,AUROC,AP,precision,recall'.split(','))
    for i,task in enumerate(attrs,1):
        for l,layer in enumerate(layers):
            for j,token in enumerate(['CLS','register_mean','patch_mean','patch_dx']):
                def xy(m):
                    return np.concatenate([data[m,c,l,j] for c in (0,i)]),np.repeat([0,1],m.sum())
                X,y=xy(train)
                scaler=StandardScaler().fit(X)
                clf=LogisticRegression(C=.01,max_iter=500).fit(scaler.transform(X),y)
                for k in keys:
                    if rows[k]['role']!='val':continue
                    A,b=xy(ids==k)
                    q=clf.predict_proba(scaler.transform(A))[:,1]
                    w.writerow([model,layer,token,task,k,len(b),roc_auc_score(b,q),average_precision_score(b,q),precision_score(b,q>=.5,zero_division=0),recall_score(b,q>=.5)])
(out/'DONE.json').write_text(json.dumps(dict(seconds=time.time()-t,peak=torch.cuda.max_memory_reserved()/2**30)))
