"""Balanced patch probes on the locked 12+2 development split."""
import csv,json,sys
from pathlib import Path
import numpy as np,torch,zarr
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score

D=Path(__file__).resolve().parent
P=D.parent/'routeA_3dflow_20261215'
W=D.parents[2]/'clean_cpt_20261123/eval_wave1_seed20261014'
sys.path.insert(0,str(W))
import wave_train_v1 as wave
wave.ROOT=D/'probe_runs'
split=json.loads((D/'splits_final.json').read_text())[0]
rng=np.random.default_rng(20261015)
samples=[]
for row in json.loads((P/'01_SPACING_MANIFEST.json').read_text()):
    key=row['volume_id']
    if key not in split['train']+split['val']:continue
    volume=zarr.open_group(str(D.parents[3]/'MitoVerse_data'/row['zarr']),mode='r')
    depth,h,w=volume['img'].shape
    for z in np.linspace(1,depth-2,12,dtype=int):
        g=volume['mito'][z]
        yy,xx=np.where(g>0)
        if not len(yy):continue
        j=rng.integers(len(yy));y,x=np.clip([yy[j]-128,xx[j]-128],0,[h-256,w-256])
        sl=np.s_[z:z+2,y:y+256,x:x+256]
        imgs=volume['img'][sl]
        gt=volume['mito'][sl]
        ok=(volume['mask'][sl]!=0 if 'mask' in volume else np.ones(gt.shape,bool))
        lab=gt[:,8::16,8::16].copy()
        lab[~ok.reshape(2,16,16,16,16).all(axis=(2,4))]=0
        valid=ok.reshape(2,16,16,16,16).all(axis=(2,4))
        tasks={}
        def balanced(name,pairs,target,eligible):
            a,b=[np.flatnonzero(eligible&(target==c)) for c in (0,1)]
            count=min(len(a),len(b),48)
            if count:
                ix=np.r_[rng.choice(a,count,False),rng.choice(b,count,False)]
                tasks[name]=(pairs[ix],target[ix].astype(int))
        ids=np.arange(512).reshape(2,16,16)
        balanced('foreground',ids.ravel()[:,None],lab.ravel()>0,valid.ravel())
        for name,a,b in [('contact',ids[:,:,:-1],ids[:,:,1:]),('same_instance',ids[:,:,:-2],ids[:,:,2:]),('cross_z',ids[0],ids[1])]:
            a,b=a.ravel(),b.ravel();l=lab.ravel()
            balanced(name,np.column_stack((a,b)),l[a]==l[b],(l[a]>0)&(l[b]>0))
        samples.append((key,imgs,tasks))
print('fixed_windows',len(samples),flush=True)
torch.cuda.set_per_process_memory_fraction(.22)
for model in wave.MODELS:
    trainer,build,_,cfg=wave.configure(model,'cellpose')
    net,_=build('cellpose');net.eval()
    records={}
    with torch.inference_mode():
        for key,imgs,tasks in samples:
            x=(torch.tensor(imgs,device='cuda').float()[:,None]/255-.5)/.25
            for scale in (256,128):
                t=x if scale==256 else F.interpolate(x,(scale,scale),mode='bilinear',align_corners=False,antialias=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    features=net.enc.get_intermediate_layers(t.repeat(1,3,1,1),n=[5,11,17,23],reshape=True)
                for layer,v in zip([5,11,17,23],features):
                    v=F.interpolate(v.float(),(16,16),mode='bilinear',align_corners=False)
                    v=F.normalize(v.permute(0,2,3,1).reshape(512,-1),dim=1).cpu().numpy()
                    for task,(ix,y) in tasks.items():
                        X=v[ix[:,0]] if ix.shape[1]==1 else np.abs(v[ix[:,0]]-v[ix[:,1]])
                        records.setdefault((layer,task,scale,key),[]).append((X,y))
    for layer in (5,11,17,23):
        for task in ('foreground','same_instance','contact','cross_z'):
            def data(scale,keys):
                a=[r for k in keys for r in records.get((layer,task,scale,k),[])]
                return (np.concatenate([r[0] for r in a]),np.concatenate([r[1] for r in a])) if a else None
            train=data(256,split['train'])
            if train is None:continue
            classifier=LogisticRegression(C=1,max_iter=500).fit(*train)
            for k in split['val']:
                for scale in (256,128):
                    valid=data(scale,[k])
                    if valid is None:continue
                    X,y=valid;p=classifier.predict_proba(X)[:,1]
                    row=dict(model=model,layer=layer,task=task,scale=scale,volume=k,n=len(y),
                             AUROC=roc_auc_score(y,p),AP=average_precision_score(y,p),
                             precision=precision_score(y,p>=.5,zero_division=0),
                             recall=recall_score(y,p>=.5,zero_division=0))
                    with (D/'RELATION_PROBE.csv').open('a',newline='') as f:
                        w=csv.DictWriter(f,row)
                        if not f.tell():w.writeheader()
                        w.writerow(row)
    print('DONE',model,flush=True)
    del net,records
