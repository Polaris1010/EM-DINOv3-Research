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
out=here/'rescue20'/'joint'/tag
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
import ast,csv,numpy as np
sys.path.insert(0,str(here.parents[3]/'frontier_baselines_20261202/joint_cem_me2_20261202'))
sys.path.insert(0,str(here.parent))
from interfaces import phase
import joint_cem_me2 as joint
joint.HERE=out
orig=joint.indomain.splits
spacing={x['volume']:ast.literal_eval(x['zyx_nm'])[-2:] for x in csv.DictReader((here.parent/'split_audit.csv').open()) if x['role']=='train'}
def split12():
    train,val,test,ex=orig()
    train=[r for r in train if r['id']!='muller21_high_c1']
    assert len(train)==12 and {r['id'] for r in train}==set(spacing)
    return train,val,[],ex
joint.indomain.splits=split12
trainer,build,d,cfg,val,reader=joint.configure(tag,'cellpose',guard())
trainer.gpu_guard=guard
ref=wave.read(W/'runs/P0/cellpose/trained.json')
sp=[spacing[r['id']] for r in split12()[0]]
active=None
def metric_hook(m,args,res):
    if active is None:return
    u=(torch.arange(16,device='cuda')+.5)*16
    rc=torch.stack(torch.meshgrid(u,u,indexing='ij'),-1)
    parts=[res if v is None else phase(m,16,16,rc*torch.tensor(v,device='cuda'),[2048,2048]) for v in active]
    return tuple(torch.stack(p).unsqueeze(1).to(y) for p,y in zip(zip(*parts),res))
def factory(h):
    net,helper=build(h)
    if arm=='C10':net.enc.rope_embed.register_forward_hook(metric_hook)
    return net,helper
trainer.build=factory
class Paired(trainer.CEMDraws):
    def batches(self,h,first,last,batch,exposure_offset=0):
        global active
        chain=hashlib.sha256()
        assert batch==4 and not exposure_offset
        with (d/(mode+'_draws.csv')).open('a') as fp:
            for step,data in enumerate(super().batches(h,first,last,batch,exposure_offset),first):
                active=[]
                for idx in (2*step,2*step+1):
                    rng=np.random.default_rng(np.random.SeedSequence([20261014,idx,1]))
                    active.extend([None,sp[int(rng.integers(len(sp)))]])
                chain.update(data[0].tobytes());chain.update(data[1].tobytes())
                if step%500==0 or step==last-1:print(step,chain.hexdigest(),file=fp,flush=True)
                yield data
trainer.CEMDraws=Paired
if mode in ['smoke','formal']:
    assert not (d/'trained.json').exists()
    trainer.train('cellpose',mode=='smoke')
    r=wave.read(d/('smoke_pass.json' if mode=='smoke' else 'trained.json'))
    for k in ('head_init_sha256','seed','lr','batch'):
        assert r[k]==ref[k],k
    assert r['frozen_encoder_verified']
    if mode=='formal':assert r['step']==40000 and r['exposures']==160000
    (out/(mode+'.pass')).touch(exist_ok=False)
elif mode=='lock':
    from itertools import product
    from collections import defaultdict
    from statistics import mean
    indomain=joint.indomain
    def evaluate(model,arm,build,run,cfg,val,reader):
        global active
        import numpy as np
        import torch
        from heads_decode import decoded_grid,predict
        from model import sha,atomic
        import bench_inputs
        import frontier_eval as fe
        import frontier_models as fm
    
        torch.set_num_threads(2)
        trained=json.loads((run/'trained.json').read_text())
        weights=run/'best.pt'
        assert trained['step']==40000 and trained['frozen_encoder_verified'] and sha(weights)==trained['weights_sha256']
        net,_=build(arm)
        net.head.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        net.eval()
        bench_inputs.cem_read=reader
        selected=[]
        for group,keys in bench_inputs.cem_items():
            chosen=sorted(keys,key=lambda r:hashlib.sha256(('20261014/'+r[0]).encode()).hexdigest())[:6]
            selected.extend((group,key) for key,_ in chosen)
        assert len(selected)==len(set(selected))==175
        val_source=indomain.source(val)
        assert val['id']=='jiang25_vol2' and val_source['img'].shape[0]==100
        lock=run/'locked.json'
        if not lock.is_file():
            options=list(product(*cfg['grid'][arm]))
            grid=defaultdict(lambda:defaultdict(list))
            def score(source,group,image,truth):
                global active
                active=None if source=='cem' else [[15.,15.]]
                maps=predict(net,image,arm)
                for params,ids in decoded_grid(arm,maps,options):
                    stats=fe.instance_repeat.score(truth,ids)
                    grid[params][source,group].append((stats['PQ'],stats['AP_75']))
            with torch.inference_mode():
                for group,key in selected:
                    score('cem',group,*reader(group,key))
                for z in range(100):
                    score('me2',val['id'],np.asarray(val_source['img'][z]),np.asarray(val_source['mito'][z]))
            rows=[]
            for params,groups in grid.items():
                assert {split:sum(len(vals) for (key,_),vals in groups.items() if key==split)
                        for split in ('cem','me2')}=={'cem':175,'me2':100}
                def aggregate(split,j):
                    return mean(mean(r[j] for r in scores) for (key,_),scores in groups.items() if key==split)
                p_c,p_m=aggregate('cem',0),aggregate('me2',0)
                rows.append(dict(params=params,cem_PQ=p_c,me2_PQ=p_m,PQ=.5*(p_c+p_m),
                                 AP75=.5*(aggregate('cem',1)+aggregate('me2',1))))
            assert len(rows)==len(options)
            rows.sort(key=lambda r:(-r['PQ'],-r['AP75'],r['params']))
            fe.write_csv(run/'validation_grid.csv',rows)
            atomic(lock,{'params':rows[0]['params'],'weights_sha256':sha(weights),'cem_examples':selected,
                         'me2_validation':val['id'],'me2_planes':100,'domain_weights':[0.5,0.5]})
    evaluate(tag,'cellpose',factory,d,cfg,val,reader)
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
    threshold=wave.read(d/'locked.json')['params'][0]
    name=tag
    text=(here/'five_transfer.py').read_text()
    code=text[text.index('split=json'):text.index('tag=sys.argv[3]')]+text[text.index("enc=net.enc\ndigest="):text.index("if tag=='transfer'")]+text[text.index("(out/'identity.json')"):]
    code=code.replace("metric=tag.startswith('C10')","metric=arm in ('C10','C11')")
    code=code.replace("cellpose')[0]>.5","cellpose')[0]>threshold")
    exec(compile(code,'five_transfer_matched','exec'))
else:raise ValueError(mode)
