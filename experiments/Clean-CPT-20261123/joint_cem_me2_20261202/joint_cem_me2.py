"""Joint 2+2 CEM/ME2 supervision for the locked Clean-CPT readouts."""
import argparse
from collections import defaultdict
from functools import partial
import hashlib
from itertools import product
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path[:0]=[str(PARENT/'mitoem2_indomain_vs_usam2'),str(PARENT)]
import mitoem2_indomain as indomain


def cuda_guard(gpu,uuid):
    import torch
    row=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid,memory.free,memory.total',
                                 '--format=csv,noheader,nounits'],text=True)
    key,free,total=(x.strip() for x in row.split(','))
    assert key==uuid==os.environ['CUDA_VISIBLE_DEVICES'] and int(free)>=6144
    cap=min(4096,int(free)-2048)
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(cap/int(total),device=0)
    print(f'physical GPU {gpu}, free {free} MiB, allocator cap {cap} MiB',flush=True)


def configure(model,arm,gpu):
    import wave_train_v1 as wave
    indomain.HERE=HERE
    configure_wave=wave.configure
    try:
        wave.configure=lambda _model, actual_arm:configure_wave(model,actual_arm)
        trainer,build,run,cfg,val=indomain.configure(arm,gpu)
    finally:
        wave.configure=configure_wave
    me_draws=trainer.CEMDraws
    import heads_data
    from wave_cem_replay import patch
    reader,cem_draws=patch(trainer,heads_data)
    manifest=json.loads((run/'protocol.json').read_text())
    cem=cem_draws()
    assert cem.image_count==20447
    source_config=dict(cem_manifest_sha=cem.prefix_sha,cem_training_images=cem.image_count,me2=manifest['train'],
                       draw_schedule=['cem','me2','cem','me2'],seed=20261014,updates=40000,batch=4)
    protocol_hash=hashlib.sha256(json.dumps(source_config,sort_keys=True).encode()).hexdigest()
    from model import atomic
    atomic(run/'protocol.json',manifest|source_config|{'global_draw_sha256':protocol_hash})

    class JointDraws(heads_data.CEMDraws):
        def __init__(self):
            self.me2=me_draws()
            self.cem=cem
            self.image_count=self.me2.image_count+self.cem.image_count
            self.prefix_sha=protocol_hash

        def sample(self,actual_arm,index):
            stream=self.cem if index%2==0 else self.me2
            return stream.sample(actual_arm,index//2)

    trainer.CEMDraws=JointDraws
    return trainer,build,run,cfg,val,reader


def evaluate(model,arm,build,run,cfg,val,reader):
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
    locked=json.loads(lock.read_text())
    assert locked['weights_sha256']==sha(weights) and locked['me2_validation']==val['id']
    params=tuple(locked['params'])
    def infer(image):
        maps=predict(net,image,arm)
        return maps[0]>cfg['inference']['semantic_threshold'],next(decoded_grid(arm,maps,[params]))[1]
    fe.OUT=HERE
    fm.model=lambda _name,_out:infer
    summarize=fe.summarize
    name=model+'-'+arm
    expected={'mb1':(2595,7),'me2':(5102,10),'hq':(20,None),'cem_validation':(1424,None)}
    fe.summarize=partial(summarize,expected=expected)
    def cases():
        yield from fe.benchmark_cases()
        for split,group,key,planes in bench_inputs.datasets():
            if split=='cem_validation':
                yield fe.Case(split,group,key,planes)
    fe.evaluate(name,False,cases=cases())
    result=HERE/'results'/name
    atomic(result/'PRIMARY_DONE.json',{'model':model,'arm':arm,'counts':expected})
    pyra(result,infer,fe,summarize)


def pyra(result,infer,fe,summarize):
    import numpy as np
    import frontier_pyra_backfill as py
    from model import atomic
    header=py.OUTPUT/'label_memmap.json'
    if not header.is_file():
        return
    prepared=json.loads((py.SOURCE/'prepared.json').read_text())
    headers=json.loads(header.read_text())
    for info in headers.values():
        info['shape']=tuple(info['shape'])
    gt,roi=(np.memmap(py.SOURCE/(key+'.nii'),mode='r',**headers[key]) for key in ('gt','mask'))
    raw=np.load(py.SOURCE/'raw_native_uint8.npy',mmap_mode='r')
    assert raw.shape==(500,4096,4096) and len(prepared['annotated_z'])==500
    def planes():
        for z in prepared['annotated_z']:
            truth=np.asarray(gt[:,:,z]); valid=np.asarray(roi[:,:,z])>0
            if prepared['transpose_xy']:
                truth,valid=truth.T,valid.T
            yield py.CASE,z,raw[z],truth,valid,True
    stage=result/'pyra_stage'
    fe.summarize=partial(summarize,expected={'me2':(500,1)})
    fe.evaluate(result.name,False,cases=[fe.Case('me2','ME2-Pyra',py.CASE,planes())],shard_dir=stage/'cases')
    fe.summarize(stage)
    from csv import DictReader
    with (stage/'summary.csv').open() as f:
        new=next(r for r in DictReader(f) if r['group']==py.CASE)
    with (result/'summary.csv').open() as f:
        rows=[r for r in DictReader(f) if r['split']=='me2' and r['group']!='ALL']+[new]
    assert len(rows)==11 and sum(int(r['n']) for r in rows)==5602
    train,val,test,excluded=indomain.splits()
    mapping={r['id']:r['me2'] for r in test}|{py.CASE:'ME2-Pyra'}
    selected=[[r for r in rows if mapping[r['group']]==s] for s in sorted(set(mapping.values()))]
    columns=('dice','iou','PQ','AP50','AP75','MAE')
    totals=[dict(aggregation=label,n=5602,**{k:mean(mean(float(r[k]) for r in g) for g in groups) for k in columns})
            for label,groups in (('11-volume macro',[[r] for r in rows]),('8-subset macro',selected))]
    fe.write_csv(result/'pyra_by_volume.csv',rows)
    fe.write_csv(result/'me2_with_pyra.csv',totals)
    atomic(result/'PYRA_DONE.json',{'case':py.CASE,'planes':500})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=('Clean-C0_100k','Clean-C1_100k'))
    parser.add_argument('arm',choices=('cellpose','panoptic'))
    parser.add_argument('gpu',type=int)
    parser.add_argument('uuid')
    args=parser.parse_args()
    cuda_guard(args.gpu,args.uuid)
    trainer,build,run,cfg,val,reader=configure(args.model,args.arm,args.gpu)
    if not (run/'smoke_pass.json').is_file():
        trainer.train(args.arm,True)
    smoke=json.loads((run/'smoke_pass.json').read_text())
    assert smoke['peak_reserved']<3*1024**3 and smoke['frozen_encoder_verified']
    if not (run/'trained.json').is_file():
        trainer.train(args.arm,False)
    evaluate(args.model,args.arm,build,run,cfg,val,reader)


if __name__=='__main__':
    main()
