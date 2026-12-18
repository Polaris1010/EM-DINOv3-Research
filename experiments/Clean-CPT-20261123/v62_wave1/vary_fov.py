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
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16),(out/'paired.csv').open('x',newline='') as fh:
    w=csv.writer(fh)
    w.writerow('model,sha,volume,z,y,x,input_sha,preprocess,layer,arm,pixels,fov_nm,source_side,cosine,valid_tokens_per_slice,reflected'.split(','))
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

            base=extract(a)
            for side in (128,192,256,320,384):
                y0,x0=y+128-side//2,x+128-side//2
                h,wid=g['img'].shape[-2:]
                raw=np.asarray(g['img'][z:z+2,max(0,y0):min(h,y0+side),max(0,x0):min(wid,x0+side)])
                pads=((0,0),(max(0,-y0),max(0,y0+side-h)),(max(0,-x0),max(0,x0+side-wid)))
                raw=np.pad(raw,pads,mode='reflect')
                assert raw.shape==(2,side,side)
                inp=(torch.as_tensor(raw,device='cuda').float()[:,None]/255-.5)/.25
                inp=F.interpolate(inp,(256,256),mode='bilinear',align_corners=False,antialias=True)
                feat=extract(inp) if side!=256 else base
                centers=(torch.arange(16,device='cuda')+.5)/8-1
                grid=torch.stack(torch.meshgrid(centers,centers,indexing='ij')[::-1],-1)*256/side
                valid=grid.abs().amax(-1)<=15/16
                for layer,(p,_,_),(q,_,_) in zip(layers,feat,base):
                    f=F.grid_sample(p.transpose(1,2).reshape(2,1024,16,16).float(),grid.expand(2,-1,-1,-1),align_corners=False)
                    sim=F.cosine_similarity(f.float(),q.transpose(1,2).reshape(2,1024,16,16).float(),dim=1)
                    v=sim[:,valid].mean().item()
                    assert np.isfinite(v) and (side!=256 or v>.9999)
                    w.writerow([model,cfg['encoder_sha256'],k,z,y,x,hashlib.sha256(raw.tobytes()).hexdigest(),'reflect_resize256',layer,'R5',256,spacing[k]*side,side,v,int(valid.sum()),int(any(sum(pair) for pair in pads))])
        fh.flush()
        print(k,round(time.time()-t,1))
(out/'DONE.json').write_text(json.dumps(dict(seconds=time.time()-t,peak_gib=torch.cuda.max_memory_reserved()/2**30)))

