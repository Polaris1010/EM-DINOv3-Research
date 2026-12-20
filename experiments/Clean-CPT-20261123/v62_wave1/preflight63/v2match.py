"""Wave 1 frozen Cellpose replay. Only the encoder checkpoint and output root vary."""
from pathlib import Path
import sys,os,json,torch,inspect,hashlib
here=Path(__file__).resolve().parent
tag,mode=sys.argv[1:]
arm,n=tag.rsplit('_',1)
folder=here/'rescue20'/arm/'formal/checkpoints'/f'step{int(n):09d}'
checkpoint=folder/'teacher_backbone.pth'
meta=json.loads((folder/'COMPLETE.json').read_text())
assert meta['step']==int(n) and meta['model']==arm
out=here/'rescue20'/'matched'/tag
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
import heads_data
from wave_cem_replay import patch
patch(trainer,heads_data)
trainer.gpu_guard=guard
ref=wave.read(W/'runs/P0/cellpose/trained.json')
assert cfg['seed']==20261014 and cfg['heads']['cellpose']['batch']==4 and cfg['heads']['cellpose']['steps']==40000
d=run/'cellpose'
if mode in ['smoke','formal']:
    assert not (d/'trained.json').exists()
    trainer.train('cellpose',mode=='smoke')
    r=wave.read(d/('smoke_pass.json' if mode=='smoke' else 'trained.json'))
    for k in ('head_init_sha256','prefix_draw_sha256','training_image_count','seed','lr','batch'):
        assert r[k]==ref[k],k
    assert r['frozen_encoder_verified']
    if mode=='formal':assert r['step']==40000 and r['exposures']==160000
    (out/(mode+'.pass')).touch(exist_ok=False)
elif mode=='eval':
    assert (out/'formal.pass').exists()
    import csv,time, numpy as np,zarr
    import torch.nn.functional as F
    D=here.parent
    B=D.parents[2]
    sys.path.insert(0,str(D))
    net,_=build('cellpose')
    p=d/'best.pt'
    assert trainer.sha(p)==wave.read(d/'trained.json')['weights_sha256']
    net.head.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
    net.eval().requires_grad_(False)
    out=out/'eval'
    out.mkdir()
    name=tag
    text=(here/'five_transfer.py').read_text()
    gate=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=True)['ema_alpha']
    text=text[:text.index('def apply(')]+"""def apply(m,args,res):
    n=int(res[0].shape[-2]**.5)
    u=(torch.arange(n,device='cuda')+.5)/n*2-1
    rc=torch.stack(torch.meshgrid(u,u,indexing='ij'),-1)
    periods=m.periods.float()
    angles=2*torch.pi*rc.reshape(-1,2,1)/periods
    coeff=np.expm1(np.tanh(gate)*np.clip(np.log(scale*16/n/12),-np.log(2),np.log(2)))
    delta=(angles*(periods>periods.median())*float(coeff)).flatten(1).repeat(1,2)
    s,c=res
    return (s.float()*delta.cos()+c.float()*delta.sin()).to(s),(c.float()*delta.cos()-s.float()*delta.sin()).to(c)
"""+text[text.index('def unit('):]
    code=text[text.index('split=json'):text.index('tag=sys.argv[3]')]+text[text.index("enc=net.enc\ndigest="):text.index("if tag=='transfer'")]+text[text.index("(out/'identity.json')"):]
    code=code.replace("metric=tag.startswith('C10')","metric=True")
    exec(compile(code,'five_transfer_matched','exec'))
else:raise ValueError(mode)
