import os,sys,json,csv
from pathlib import Path
import numpy as np,zarr,torch
import torch.nn.functional as F
D=Path(__file__).resolve().parent
W=D.parents[2]/'clean_cpt_20261123/eval_wave1_seed20261014'
sys.path.insert(0,str(W))
import wave_train_v1 as wave
wave.ROOT=D/'frozen'
torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
def norm(v):return F.normalize(v.float().flatten(2).transpose(1,2),dim=-1)[0]
@torch.no_grad()
def run(name):
 trainer,build,_,cfg=wave.configure(name,'cellpose')
 path=W/'runs'/name/'cellpose'
 rec=json.loads((path/'trained.json').read_text())
 assert trainer.sha(path/'best.pt')==rec['weights_sha256'] and rec['step']==40000
 net,_=build('cellpose')
 net.head.load_state_dict(torch.load(path/'best.pt',map_location='cpu',weights_only=True))
 net.eval()
 assert not any(p.requires_grad for p in net.enc.parameters())
 for row in json.loads((D/'01_SPACING_MANIFEST.json').read_text()):
    if row['split'] not in ('train','val'):continue
    a=zarr.open_group(str(D.parents[3]/'MitoVerse_data'/row['zarr']),mode='r')
    z,h,w=row['native_shape']
    i=z//2
    gt=a['mito'][i]
    if 'mask' in a:gt=np.where(a['mask'][i]!=0,gt,0)
    yy,xx=np.where(gt)
    if not len(yy):continue
    j=len(yy)//2
    y,x=np.clip([yy[j]-128,xx[j]-128],0,[h-256,w-256])
    sl=np.s_[y:y+256,x:x+256]
    x0=torch.tensor(a['img'][i][sl],device='cuda').float()[None,None]/255
    x0=(x0-.5)/.25
    target=torch.tensor(gt[sl].astype('int64'),device='cuda')
    valid=torch.tensor(a['mask'][i][sl]!=0,device='cuda') if 'mask' in a else torch.ones_like(target,dtype=torch.bool)
    ids=target.reshape(16,16,16,16).permute(0,2,1,3).reshape(256,-1).mode(1).values
    ok=valid.reshape(16,16,16,16).all(3).all(1).flatten()
    ix=(ids>0)&ok
    def resize(t,n):return F.interpolate(t,(n,n),mode='bilinear',align_corners=False,antialias=True)
    for tag,t in [('original',x0),('invert',-x0),('contrast',x0*.8),('bright',(x0+.2).clamp(-2,2)),('scale75',resize(x0,192)),('scale50',resize(x0,128)),('interp75',resize(resize(x0,192),256)),('interp50',resize(resize(x0,128),256)),('raw_invert',-x0),('raw_zero',x0*0),('raw_contrast',x0*.8),('raw_highpass',x0-F.avg_pool2d(x0,15,1,7,count_include_pad=False))]:
        if tag.startswith('raw_'):fs=ref
        else:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                fs=net.enc.get_intermediate_layers(t.repeat(1,3,1,1),n=[5,11,17,23],reshape=True)
            fs=[resize(v.float(),16) for v in fs]
        if tag=='original':ref=fs
        pred=net.head(fs,t if tag.startswith('raw_') else x0)[0,0].sigmoid()
        if tag=='original':p0=pred
        pos=(pred>.5)&valid;fg=(target>0)&valid
        dice=(2*(pos&fg).sum()/(pos.sum()+fg.sum()).clamp(min=1)).item()
        for layer,v,u in zip([5,11,17,23],fs,ref):
            b,c=norm(v),norm(u);rel=b@b.T
            same=ids[:,None]==ids[None,:]
            pairs=ix[:,None]&ix[None,:]&~torch.eye(256,dtype=torch.bool,device='cuda')
            def avg(mask):return rel[mask].mean().item() if mask.any() else None
            record=dict(model=name,volume=row['volume_id'],z=i,y=int(y),x=int(x),condition=tag,layer=layer,cosine=(b*c).sum(-1).mean().item(),relation_shift=(rel-c@c.T).abs().mean().item(),within=avg(pairs&same),between=avg(pairs&~same),fg_bg=avg(ix[:,None]&(ok&~ix)[None,:]),dice=dice,prob_shift=(pred-p0).abs()[valid].mean().item())
            with open('05_FEATURE_DIAGNOSTICS.csv','a',newline='') as out:
                wr=csv.DictWriter(out,record)
                if not out.tell():wr.writeheader()
                wr.writerow(record)
    print(name,row['volume_id'],torch.cuda.max_memory_reserved()/2**30,flush=True)
for model in wave.MODELS:run(model)
print('DONE')
