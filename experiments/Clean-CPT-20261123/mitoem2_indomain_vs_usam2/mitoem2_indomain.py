"""Train and evaluate the locked Wave 1 readouts on the local ME2 train split."""
import argparse
from collections import defaultdict
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
BASE = FRONTIER.parent
DATA = BASE.parent / 'MitoVerse_data'
WAVE = BASE / 'clean_cpt_20261123/eval_wave1_seed20261014'
sys.path.insert(0, str(FRONTIER))
sys.path.insert(0, str(WAVE))
SEED = 20261014


def guard(index, uuid):
    buf = subprocess.check_output(['nvidia-smi','-i',str(index),'--query-gpu=uuid,memory.free,memory.total',
                                   '--format=csv,noheader,nounits'],text=True)
    key,free,total = (v.strip() for v in buf.split(','))
    assert key == uuid == os.environ['CUDA_VISIBLE_DEVICES']
    buf = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    for line in buf.splitlines():
        gpu,pid = (v.strip() for v in line.split(','))
        if gpu != uuid:
            continue
        argv = (Path('/proc') / pid / 'cmdline').read_bytes().split(b'\0')
        assert os.fsencode(FRONTIER/'frontier_pyra_backfill.py') in argv and not any(
            a in (b'microsam2-ais',b'nnunet-cc',b'nnunet-watershed') for a in argv), pid
    assert int(free)>=12*1024, free
    import torch
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(7 * 1024 / int(total), device=0)
    print('GPU',index,'initial free MiB',free,'allocator limit GiB 7',flush=True)


def splits():
    manifest = json.loads((DATA/'splits/mitoem2.0.json').read_text())
    by = {split:[r for r in manifest['volumes'] if r['split']==split] for split in ('train','val','test')}
    assert [len(by[s]) for s in by]==[14,1,10]
    assert [r['id'] for r in by['val']]==['jiang25_vol2']
    # The local Pyra entry points to an unsplit source volume and explicitly requests region coordinates.
    excluded = [r for r in by['train'] if r['me2']=='ME2-Pyra']
    assert len(excluded)==1 and 'region' in excluded[0]['note']
    train = [r for r in by['train'] if r not in excluded]
    assert len({r['zarr'] for r in train+by['val']+by['test']})==24
    return train, by['val'][0], by['test'], excluded[0]


def source(row):
    import zarr
    g = zarr.open_group(str(DATA/row['zarr']),mode='r')
    assert g['img'].shape==g['mito'].shape and g['img'].dtype.name=='uint8', row['id']
    if row['id'].startswith('han24'):
        assert 'mask' in g and g['mask'].shape==g['img'].shape
    return g


def configure(arm, gpu):
    import numpy as np
    import wave_train_v1 as wave
    wave.ROOT=HERE
    trainer, build, root, cfg = wave.configure('Clean-C0_100k',arm)
    from heads_data import CEMDraws
    from heads_targets import instance_target
    assert cfg['seed']==SEED and cfg['heads'][arm]['batch']==4 and cfg['heads'][arm]['steps']==40000
    train, val, test, excluded = splits()
    manifest = dict(train=train, validation=val, test=test, excluded_train_placeholder=excluded,
                    train_sampling='uniform volume, uniform z and XY crop, reject fully invalid tiles, random flips',
                    seed=SEED, batch=4, steps=40000, encoder_sha256=cfg['encoder_sha256'])
    (root/arm).mkdir(exist_ok=True)
    (root/arm/'protocol.json').write_text(json.dumps(manifest,indent=2)+'\n')

    class Draws(CEMDraws):
        def __init__(self):
            self.groups=[source(row) for row in train]
            self.image_count=sum(g['img'].shape[0] for g in self.groups)
            self.prefix_sha=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()

        def sample(self, arm, index):
            rng=np.random.default_rng(np.random.SeedSequence([SEED,index,1]))
            g=self.groups[int(rng.integers(len(self.groups)))]
            depth,h,w=g['img'].shape
            assert min(h,w)>=256
            for _ in range(512):
                z,y,x=map(int,(rng.integers(depth),rng.integers(h-255),rng.integers(w-255)))
                region=np.s_[z,y:y+256,x:x+256]
                valid=np.asarray(g['mask'][region])!=0 if 'mask' in g else np.ones((256,256),bool)
                if valid.any():
                    break
            else:
                raise RuntimeError('No valid tile found for this sampling index')
            image=np.asarray(g['img'][region])
            labels=np.asarray(g['mito'][region])
            values,inv=np.unique(labels[valid],return_inverse=True)
            ids=np.full(labels.shape,-1,dtype=np.int32)
            ids[valid]=inv.ravel()+int(values[0]!=0)
            for axis in (0,1):
                if rng.integers(2):
                    image,ids=np.flip(image,axis),np.flip(ids,axis)
            return image,ids,instance_target(arm,np.ascontiguousarray(ids))

    trainer.CEMDraws=Draws
    trainer.gpu_guard=lambda:gpu
    preview = trainer.smoke_preview
    def positive_previews(mode, examples, destination):
        draws = Draws()
        chosen = []
        for index, raw, ids, target in examples:
            if not (ids > 0).any():
                for offset in range(10000,10128):
                    raw, ids, target = draws.sample(mode,index+offset)
                    if (ids > 0).any():
                        break
                else:
                    raise RuntimeError('No foreground preview found')
            chosen.append((index,raw,ids,target))
        preview(mode,chosen,destination)
    trainer.smoke_preview=positive_previews
    return trainer,build,root/arm,cfg,val


def evaluate(arm, build, directory, cfg, val):
    import numpy as np
    import torch
    from functools import partial
    from heads_decode import predict,decoded_grid
    import frontier_eval as fe
    import frontier_models as fm
    trained=json.loads((directory/'trained.json').read_text())
    path=directory/'best.pt'
    from model import sha,atomic
    assert trained['step']==40000 and trained['frozen_encoder_verified'] and sha(path)==trained['weights_sha256']
    net,_=build(arm)
    net.head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    net.eval()
    locked=directory/'locked.json'
    if not locked.exists():
        with torch.inference_mode():
            settings=list(product(*cfg['grid'][arm]))
            scores=defaultdict(list)
            g=source(val)
            assert g['img'].shape[0]==100
            for z in range(100):
                maps=predict(net,np.asarray(g['img'][z]),arm)
                truth=np.asarray(g['mito'][z])
                for params,ids in decoded_grid(arm,maps,settings):
                    row=fe.instance_repeat.score(truth,ids)
                    scores[params].append((row['PQ'],row['AP_75']))
            rows=[dict(params=params,PQ=statistics.mean(r[0] for r in vals),AP75=statistics.mean(r[1] for r in vals),n=100)
                  for params,vals in scores.items()]
        assert len(rows)==len(settings) and all(len(v)==100 for v in scores.values())
        rows.sort(key=lambda r:(-r['PQ'],-r['AP75'],r['params']))
        fe.write_csv(directory/'validation_grid.csv',rows)
        atomic(locked,dict(params=rows[0]['params'],validation=val['id'],n=100,weights_sha256=sha(path)))
    receipt=json.loads(locked.read_text())
    assert receipt['validation']==val['id'] and receipt['n']==100 and receipt['weights_sha256']==sha(path)
    params=tuple(receipt['params'])
    def infer(image):
        maps=predict(net,image,arm)
        return maps[0]>cfg['inference']['semantic_threshold'], next(decoded_grid(arm,maps,[params]))[1]
    fe.OUT=HERE
    fm.model=lambda _name,_out:infer
    fe.summarize=partial(fe.summarize,expected={'mb1':(2595,7),'me2':(5102,10)})
    fe.evaluate('me2-indomain-'+arm,False,cases=(row for row in fe.benchmark_cases() if row.split in ('mb1','me2')))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=('panoptic','cellpose'))
    p.add_argument('gpu',type=int)
    p.add_argument('uuid')
    a=p.parse_args()
    guard(a.gpu,a.uuid)
    tr,build,d,cfg,val=configure(a.arm,a.gpu)
    if not (d/'smoke_pass.json').is_file():
        tr.train(a.arm,True)
    if not (d/'trained.json').is_file():
        tr.train(a.arm,False)
    evaluate(a.arm,build,d,cfg,val)


if __name__=='__main__':
    main()
