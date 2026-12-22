"""Wave 1 frozen Cellpose replay. Only the encoder checkpoint and output root vary."""
from pathlib import Path
import sys,os,json,torch,inspect,hashlib
here=Path(__file__).resolve().parent
tag,mode=sys.argv[1:]
r=here/'rescue20'
name=tag+'_'+mode
arm,n=tag.rsplit('_',1)
folder=here/('rescue20' if arm in ('C10-v2','C00-sqrtN') else 'w3_day' if arm in ['C01','C11'] else 'w2_b')/arm/'formal/checkpoints'/f'step{int(n):09d}'
checkpoint=folder/'teacher_backbone.pth'
meta=json.loads((folder/'COMPLETE.json').read_text())
assert meta['step']==int(n) and meta['model']==arm
original=(r/'joint' if mode=='joint' else r/'matched' if arm in ('C10-v2','C00-sqrtN') else here/'w3_day/matched')/tag/'runs'/tag/'cellpose'
out=r/'extra23'/'pyra2'/name
out.mkdir(parents=True,exist_ok=True)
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
    torch.cuda.set_per_process_memory_fraction(10*2**30/torch.cuda.get_device_properties(0).total_memory)
    assert torch.cuda.mem_get_info()[0]>11*2**30
    return int(os.environ['GPU_INDEX'])
guard()
import csv,numpy as np
from functools import partial
sys.path.insert(0,str(here.parent))
from interfaces import phase
sys.path.insert(0,str(here.parents[3]/'frontier_baselines_20261202'))
trainer,build,_,cfg=wave.configure(tag,'cellpose')
import frontier_eval as fe,frontier_models as fm
import bench_inputs as bi,heads_data,evaluate_heads as ev,wave_eval
from wave_cem_replay import patch
bi.cem_read,_=patch(trainer,heads_data)
ev.cem_read=bi.cem_read
torch.set_num_threads(2)
trained=wave.read(original/'trained.json')
p=original/'best.pt'
assert trained['step']==40000 and trained['frozen_encoder_verified'] and trainer.sha(p)==trained['weights_sha256']
net,_=build('cellpose')
net.head.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
net.eval().requires_grad_(False)
spacing=None
v2=arm=='C10-v2'
if v2:gate=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=True)['ema_alpha']
def hook(m,args,res):
    if spacing is None:return
    n=int(res[0].shape[-2]**.5)
    assert n==16
    xy=torch.tensor(spacing,device='cuda',dtype=torch.float32)
    u=(torch.arange(n,device='cuda')+.5)/n
    uv=torch.stack(torch.meshgrid(u,u,indexing='ij'),-1)
    if not v2:return tuple(a.to(b) for a,b in zip(phase(m,n,n,uv*256*xy,[2048,2048]),res))
    periods=m.periods.float()
    angles=2*torch.pi*(uv*2-1).reshape(-1,2,1)/periods
    delta=(angles*(periods>periods.median())*torch.expm1(float(np.tanh(gate))*(xy/12).clamp(.5,2).log())[:,None]).flatten(1).repeat(1,2)
    s,c=res
    return (s.float()*delta.cos()+c.float()*delta.sin()).to(s),(c.float()*delta.cos()-s.float()*delta.sin()).to(c)
if arm in ('C10','C11','C10-v2'):net.enc.rope_embed.register_forward_hook(hook)
infer=partial(ev.predict,net,arm='cellpose')
import struct
src=here.parents[3]/'clean_cpt_20261123/pyra_full_benchmark_20261130'
prepared=json.loads((src/'prepared.json').read_text())
raw=np.load(src/'raw_native_uint8.npy',mmap_mode='r')
assert raw.shape==(500,4096,4096) and raw.dtype==np.uint8 and list(prepared['annotated_z'])==list(range(500))
for file in ['gt','raw','mask']:
    with (src/(file+'.nii')).open('rb') as fp:
        assert struct.unpack_from('<3f',fp.read(128),80)==(8.,8.,30.)
headers=json.loads((here.parents[3]/'frontier_baselines_20261202/pyra_backfill_20261202/label_memmap.json').read_text())
def planes(k):
    h=headers[k];h['shape']=tuple(h['shape'])
    a=np.memmap(src/(k+'.nii'),mode='r',**h)
    return a.transpose(2,1,0) if prepared['transpose_xy'] else a.transpose(2,0,1)
truth,valid=planes('gt'),planes('mask')
assert truth.shape==valid.shape==raw.shape
import time
lock=wave.read(r/'bench'/name/'lock_receipt.json')
assert lock['encoder']==meta['teacher_sha256'] and lock['head']==trainer.sha(p)
receipt=lock['receipt']
assert len(set(map(tuple,receipt['cem_examples' if mode=='joint' else 'examples'])))==175
if mode=='joint':assert receipt['me2_validation']=='jiang25_vol2' and receipt['me2_planes']==100 and receipt['domain_weights']==[.5,.5]
params=tuple(receipt['params'])
ev.OUT=out;ev.CONFIG=cfg
spacing=[8.,8.]
print('LOCK',name,params,spacing,raw.shape,flush=True)
def stat(z):
    maps=infer(raw[z])
    mask=maps[0]>cfg['inference']['semantic_threshold']
    ids=next(ev.decoded_grid('cellpose',maps,[params]))[1]
    v=valid[z]>0
    assert v.any()
    result=fe.score_plane(mask,ids,np.asarray(truth[z]),v)
    return dict(z=z,dice=result['semantic']['dice'],iou=result['semantic']['iou'],**result['instances'])
rows=[]
with torch.inference_mode():
    for z in range(500):
        f=out/f'z{z:03d}.json'
        if not f.exists():
            row=stat(z)
            t=f.with_suffix('.part');t.write_text(json.dumps(row,allow_nan=False,default=float));t.replace(f)
        rows.append(json.loads(f.read_text()))
        if z%10==0: print(time.ctime(),name,z,torch.cuda.max_memory_reserved()/2**30)
fe.write_csv(out/'planes.csv',rows)
fe.write_csv(out/'summary.csv',[dict(model=name,split='me2',group='me2-pyra_test01',n=500,**{k:np.mean([x[k] for x in rows]) for k in 'dice iou PQ SQ RQ AP50 AP75 F1_50 F1_75 MAE'.split()})])
