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
out=here/'w3_day'/'probes'/tag
W=here.parents[3]/'clean_cpt_20261123/eval_wave1_seed20261014'
sys.path.insert(0,str(W))
import wave_train_v1 as wave
wave.ROOT=out
wave.MODELS[tag]=(tag,meta['teacher_sha256'])
src=inspect.getsource(wave.configure)
src=src[:src.index('    checkpoint =')]+ '    checkpoint = selected_path\n'+src[src.index('    assert train_heads.sha'):]
wave.selected_path=checkpoint
src=src[:src.index('        torch.manual_seed')]+"""        return enc.eval().requires_grad_(False).cuda()
    return build(arm),cfg
"""
exec(src,vars(wave))
def guard():
    assert torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['CUDA_VISIBLE_DEVICES'].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(5*2**30/torch.cuda.get_device_properties(0).total_memory)
    assert torch.cuda.mem_get_info()[0]>5.5*2**30
    return int(os.environ['GPU_INDEX'])
guard()

import time,csv,ast,zarr,numpy as np
import torch.nn.functional as F
D=here.parent
B=D.parents[2]
sys.path.insert(0,str(D))
from interfaces import phase
enc,cfg=wave.configure(tag,'cellpose')
digest=cfg['encoder_sha256']
split=json.loads((D.parent/'stage2_routeA_screen_20261215/splits_final.json').read_text())[0]
paths={x['volume_id']:x['zarr'] for x in json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text()) if x['volume_id'] in split['train']+split['val']}

keys=['openorganelle_jrc_mus-kidney_recon-1_test0','han24_pos2','jiang25_vol2','muller21_high_c1','kunduri22_train02']
assert all(k in paths for k in keys)

rows={x['volume']:x for x in csv.DictReader((D/'split_audit.csv').open())}

(out/'identity.json').write_text(json.dumps(dict(encoder=digest,tag=tag)))
def apply(m,args,res):
    n=int(res[0].shape[-2]**.5)
    u=(torch.arange(n,device='cuda')+.5)*256/n
    rc=torch.stack(torch.meshgrid(u,u,indexing='ij'),-1)*scale
    return tuple(a.to(b) for a,b in zip(phase(m,n,n,rc,[2048,2048]),res))
def unit(x):return F.normalize(x.float(),dim=-1)
def tokens(a):
    return enc.get_intermediate_layers(a.repeat(1,3,1,1),n=[5,11,17,23],return_class_token=True,return_extra_tokens=True)
features=[]
with torch.inference_mode(),(out/'probe.csv').open('x',newline='') as fp:
 w=csv.writer(fp);w.writerow('volume role layer mode cosine fg_gap'.split())

 for k in keys:
    role=rows[k]['role']
    g=zarr.open_group(str(B.parent/'MitoVerse_data'/paths[k]),mode='r')
    spacing=ast.literal_eval(rows[k]['zyx_nm'])
    assert list(g.attrs.asdict()['mitoverse']['voxel_nm'])[::-1]==spacing
    depth,h,width=g['img'].shape
    slices=[np.s_[z,h//2-128:h//2+128,width//2-128:width//2+128] for z in np.linspace(0,depth-1,14,dtype=int)[1:-1]]
    a=torch.as_tensor(np.stack([g['img'][s] for s in slices]),device='cuda').float()[:,None]/63.75-2
    lab=np.stack([g['mito'][s] for s in slices])[:,8::16,8::16].astype(int)
    if 'mask' in g:lab[np.stack([g['mask'][s] for s in slices])[:,8::16,8::16]==0]=-1
    lab=torch.tensor(lab.flatten(),device='cuda')
    scale=spacing[-1]
    metric=arm in ('C10','C11')
    hook=enc.rope_embed.register_forward_hook(apply) if metric else None
    ref=tokens(a)
    for mode in ('native','half','true_spacing','wrong_spacing','invert','contrast'):
        if hook:hook.remove()
        scale=spacing[-1]*(2 if mode=='wrong_spacing' else 1)
        hook=enc.rope_embed.register_forward_hook(apply) if metric or mode.endswith('spacing') else None
        x={'invert':-a,'contrast':a*.8,'half':F.interpolate(a,128,mode='bilinear',align_corners=False,antialias=True)}.get(mode,a)
        for l,(p0,_,_),(t,c,r) in zip([5,11,17,23],ref,tokens(x)):
            if mode=='half':t=F.interpolate(t.transpose(1,2).reshape(len(a),1024,8,8),(16,16),mode='bilinear',align_corners=False).flatten(2).transpose(1,2)
            q=unit(t.flatten(0,1))
            gap=''
            if (lab>0).any() and (lab==0).any():
                fg=q[lab>0].mean(0);gap=float(fg@(fg-q[lab==0].mean(0)))
            w.writerow([k,role,l,mode,float((q*unit(p0.flatten(0,1))).sum(-1).mean()),gap])
            if mode in ('native','invert','contrast'):features.append((k,l,mode,[unit(x.mean(1)).cpu().numpy() for x in (t,r)]))
    fp.flush()

    if hook:hook.remove()
with (out/'attributes.csv').open('x',newline='') as f:
 w=csv.writer(f);w.writerow(['held_out','layer','attribute','train_windows','accuracy','token'])
 for k in keys:
    for l in [5,11,17,23]:
       for j,token in enumerate(['patch','register']):
        for mode in ['invert','contrast']:
            def xy(test):
                r=[(m,x[j]) for key,layer,m,x in features if layer==l and m in ['native',mode] and (key==k if test else key!=k and rows[key]['role']=='train')]
                return np.concatenate([x for _,x in r]),np.concatenate([np.full(len(x),1 if m==mode else -1) for m,x in r])
            x,y=xy(False);t,u=xy(True)
            mu=x.mean(0);x=x-mu
            pred=(t-mu)@x.T@np.linalg.solve(x@x.T+.01*np.eye(len(x)),y)
            w.writerow([k,l,mode,len(x),float((np.sign(pred)==u).mean()),token])
(out/'DONE').touch()
