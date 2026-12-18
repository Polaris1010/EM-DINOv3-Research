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
    w.writerow('model,sha,volume,z,y,x,input_sha,preprocess,layer,arm,pixels,fov_nm,ref_nm,cosine,fg_gap,register_norm'.split(','))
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
            lab=torch.as_tensor(np.asarray(g['mito'][sl]).astype('int64')[:,8::16,8::16].copy(),device='cuda').flatten()
            if 'mask' in g:
                valid=torch.as_tensor(np.asarray(g['mask'][sl])[:,8::16,8::16].copy(),device='cuda').flatten()!=0
                lab[~valid]=-1
            base=extract(a)
            def record(arm,feat,n):
                for l,(p,c,r),(p0,_,_) in zip(layers,feat,base):
                    assert r.shape==(2,4,1024)
                    v=align(p).flatten(0,1)
                    cos=F.cosine_similarity(v,align(p0).flatten(0,1)).mean().item()
                    gap=''
                    if (lab>0).any() and (lab==0).any():
                        norm=F.normalize(v)
                        fg=norm[lab>0].mean(0)
                        gap=float(fg@(fg-norm[lab==0].mean(0)))
                    assert np.isfinite(cos)
                    w.writerow([model,cfg['encoder_sha256'],k,z,y,x,sha,'uint8_center0.5_div0.25',l,arm,n,spacing[k]*256,ref,cos,gap,r.float().norm(dim=-1).mean().item()])
            if mode=='scale':
                for n in [128,192,256,320,384]:
                    image=a if n==256 else F.interpolate(a,(n,n),mode='bilinear',align_corners=False,antialias=True)
                    record('R0' if n==256 else 'R4',base if n==256 else extract(image),n)
                    record('R2',extract(image,spacing[k]*256),n)
                    record('R3',extract(image,spacing[keys[(j+3)%len(keys)]]*256),n)
                torch.save(dict(features=[tuple(q.cpu().half() for q in triple) for triple in base],sha=sha,weights=cfg['encoder_sha256'],layers=layers,zyx=[z,y,x],spacing=spacing[k],preprocess='uint8_center0.5_div0.25',transform='native'),out/f'{k}_{idx}.pt')
            else:
                inv=extract(-a)
                record('G5_invert',inv,256)
                for name,v in [('contrast',a*.75),('noise',a+.1*torch.randn_like(a)),('blur',F.avg_pool2d(a,5,1,2))]:
                    record('G5_'+name,extract(v),256)
                donor=[]
                hook=enc.blocks[12].register_forward_pre_hook(lambda m,args:donor.append(args[0].clone()))
                extract(-a)
                hook.remove()
                for op in ['zero','random','swap','paired']:
                    def change(m,args):return (intervene(args[0],4,op,donor[0],int(idx)),*args[1:])
                    hook=enc.blocks[12].register_forward_pre_hook(change)
                    try:record('G4_block12_'+op,extract(a),256)
                    finally:hook.remove()
        fh.flush()
        print(k,len(points),round(time.time()-t,1),torch.cuda.max_memory_reserved()/2**30)
(out/'DONE.json').write_text(json.dumps(dict(seconds=time.time()-t,peak_gib=torch.cuda.max_memory_reserved()/2**30)))
