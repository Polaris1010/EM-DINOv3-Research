"""Wave 1 frozen Cellpose replay. Only the encoder checkpoint and output root vary."""
from pathlib import Path
import sys,os,json,torch,inspect,hashlib
here=Path(__file__).resolve().parent
tag,mode=sys.argv[1:]
r=here/'rescue20'
name=tag+'_'+mode
arm,n=tag.rsplit('_',1)
folder=here/('rescue20' if arm=='C00-sqrtN' else 'w3_day' if arm in ['C01','C11'] else 'w2_b')/arm/'formal/checkpoints'/f'step{int(n):09d}'
checkpoint=folder/'teacher_backbone.pth'
meta=json.loads((folder/'COMPLETE.json').read_text())
assert meta['step']==int(n) and meta['model']==arm
original=(r/'joint' if mode=='joint' else r/'matched' if arm=='C00-sqrtN' else here/'w3_day/matched')/tag/'runs'/tag/'cellpose'
out=r/'bench'/name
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
    torch.cuda.set_per_process_memory_fraction(5*2**30/torch.cuda.get_device_properties(0).total_memory)
    assert torch.cuda.mem_get_info()[0]>5.5*2**30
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
with torch.inference_mode():
    if mode=='joint':
        receipt=wave.read(original/'locked.json')
        assert receipt['weights_sha256']==trainer.sha(p) and receipt['me2_validation']=='jiang25_vol2'
        assert len(set(map(tuple,receipt['cem_examples'])))==175 and receipt['me2_planes']==100 and receipt['domain_weights']==[.5,.5]
        params=tuple(receipt['params'])
    else:
        ev.OUT=out
        ev.CONFIG=cfg
        wave_eval.install_metrics(ev)
        real_sha=ev.sha
        def src_sha(path):
            return real_sha(p if path==out/'best.pt' else wave.HIST/path.name if path in (out/'heads_decode.py',out/'config.json') else path)
        ev.sha=src_sha
        params=ev.choose('cellpose',infer,out)
        receipt=wave.read(out/'locked.json')
        assert len(set(map(tuple,receipt['examples'])))==175
    (out/'lock_receipt.json').write_text(json.dumps(dict(model=name,encoder=meta['teacher_sha256'],head=trained['weights_sha256'],receipt=receipt)))
    print('LOCKED',params,flush=True)
    mb={x['id']:x.get('spacing_yx_nm') for x in wave.read(bi.MB/'MB1_benchmark_manifest.json')['entries']}
    me={x['volume_id']:x['spacing_zyx_nm'][-2:] for x in wave.read(here.parent.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json') if x['dataset']=='ME2' and x.get('spacing_zyx_nm')}
    def cases():
        global spacing
        for case in fe.benchmark_cases():
            if case.split=='mb1':spacing=mb[case.key]
            elif case.split=='me2':spacing=me[case.key]
            elif case.split=='hq':spacing=[5.,5.]
            else:raise ValueError(case.split)
            if spacing is not None and (len(spacing)!=2 or not all(x and float(x)>0 for x in spacing)):spacing=None
            print(case.split,case.key,'yx_nm',spacing,flush=True)
            yield case
        spacing=None
        for split,group,key,planes in bi.datasets():
            if split=='cem_validation':yield fe.Case(split,group,key,planes)
    def segment(image):
        maps=infer(image)
        return maps[0]>cfg['inference']['semantic_threshold'],next(ev.decoded_grid('cellpose',maps,[params]))[1]
    fe.OUT=out
    fm.model=lambda *_:segment
    fe.summarize=partial(fe.summarize,expected={'mb1':(2595,7),'me2':(5102,10),'cem_validation':(1424,None),'hq':(20,None)})
    fe.evaluate(name,False,cases=cases())
    result=out/'results'/name/'summary.csv'
    rows=[v for v in csv.DictReader(result.open()) if v['group']=='ALL']
    assert len(rows)==4
    (out/'complete.json').write_text(json.dumps(rows))
