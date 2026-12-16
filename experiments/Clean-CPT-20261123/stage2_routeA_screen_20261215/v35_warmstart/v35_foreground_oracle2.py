"""Matched foreground interventions using one shared 2D flow pass per volume."""
import csv, json, os, sys
from pathlib import Path
import numpy as np, torch
D=Path(__file__).resolve().parent
P=D.parent
R=P.parent/'r2_survival_20261203'
U=R/'final_3d_unification'
sys.path[:0]=[str(U),str(P.parent/'routeA_3dflow_20261215')]
import final3d as f
from oracle import metrics,VolumeScore
from context_core import encode
from run_context import smooth
from wave_b_eval import predict
from heads_decode import decoded_grid
from topology import Link

def write(row):
    with (D/'FOREGROUND_FP_FN_ORACLE.csv').open('a',newline='') as output:
        w=csv.DictWriter(output,row)
        if not output.tell():w.writeheader()
        w.writerow(row)

@torch.no_grad()
def run():
    assert os.getenv('TMUX') and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.25)
    out=D/'fg_oracle_v2';out.mkdir()
    net,par=f.load_head('c1_joint_20261015',out)
    lock=json.loads((U/'pp3_lock.json').read_text())['base']
    with (P.parent/'routeA_3dflow_20261215/02_CONTROLS.csv').open() as q:
        old={r['volume']:r for r in csv.DictReader(q) if r['method']=='O5'}
    assert len(old)==17
    arms=('OFP','OFN','O5')
    for pyra in (False,True):
        for v in f.volumes({k for k in old if ('pyra' in k.lower())==pyra}):
            print('START',v.key,flush=True)
            directory=out/v.key;directory.mkdir()
            links={k:Link(*lock) for k in arms}
            arrays={k:np.lib.format.open_memmap(directory/f'{k}_fragments.npy',mode='w+',dtype='uint32',shape=v.shape) for k in arms}
            def forward(z):return predict(net,np.asarray(v.raw[z]))[0]
            a=b=forward(0);c=forward(1)
            threshold=par[0]
            for z in range(v.shape[0]):
                g,m=v.gt(z)
                gt=np.asarray(g)>0
                if m is not None:gt&=m
                fmap=encode(net,np.asarray(v.raw[z])).float().cpu().numpy()
                sm=smooth((a,b,c),'middle_heavy','cellpose')[:3].copy()
                initial=sm[0]>threshold
                for k,fg in zip(arms,(initial & gt,initial|gt,gt)):
                    sm[0]=fg
                    _,ids=next(decoded_grid('cellpose',sm,[par[:3]]))
                    links[k].add(z,ids,fmap);arrays[k][z]=ids
                a,b,c=b,c,forward(z+2) if z+2<v.shape[0] else c
                if z%100==0:print(v.key,z,flush=True)
            for k in arms:
                lut=links[k].finish()
                labels=np.lib.format.open_memmap(directory/f'{k}.npy',mode='w+',dtype='uint32',shape=v.shape)
                score=VolumeScore()
                scored=set(v.score_indices)
                for z in range(v.shape[0]):
                    labels[z]=lut[z][arrays[k][z]]
                    if z in scored:
                        g,m=v.gt(z);score.add(g,labels[z],m)
                labels.flush()
                q=metrics(score);ap=q['AP50_3D'];rq=2*ap/(1+ap)
                gt_hit={i for i,j in score.overlaps};pred_hit={j for i,j in score.overlaps}
                row=dict(volume=v.key,method=k,scope=('Pyra' if pyra else v.split),
                         zero_fp=len(score.pred)-len(pred_hit),complete_fn=len(score.gt)-len(gt_hit),
                         fragments_per_matched_gt=len(score.overlaps)/max(1,len(gt_hit)),
                         SQ=q['PQ3D']/rq if rq else 0,RQ=rq,**q)
                if k=='O5':
                    assert abs(q['PQ3D']-float(old[v.key]['PQ3D']))<1e-6,(v.key,q,old[v.key])
                write(row)
            print('DONE',v.key,flush=True)
run()


