"""Balanced patch probes on the locked 12+2 development split."""
import csv,json,sys
from pathlib import Path
import numpy as np,torch,zarr
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score

WORK=Path(__file__).resolve().parent
D=WORK.parent
P=D.parent/'routeA_3dflow_20261215'
W=D.parents[2]/'clean_cpt_20261123/eval_wave1_seed20261014'
sys.path.insert(0,str(W))
import wave_train_v1 as wave
wave.ROOT=WORK/'probe_runs'
split=json.loads((D/'splits_final.json').read_text())[0]
rng=np.random.default_rng(20261015)
samples=[]
for row in json.loads((P/'01_SPACING_MANIFEST.json').read_text()):
    key=row['volume_id']
    if key not in split['train']+split['val']:continue
    volume=zarr.open_group(str(D.parents[3]/'MitoVerse_data'/row['zarr']),mode='r')
    depth,h,w=volume['img'].shape
    for z in np.unique(np.linspace(1,depth-2,48,dtype=int)):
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
        ids=np.arange(512).reshape(2,16,16)
        l=lab.ravel()
        volume_sizes=dict(zip(*np.unique(gt[ok],return_counts=True)))
        touches=set()
        for axis in (1,2):
            a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None)
            a,b=tuple(a),tuple(b)
            eligible=(gt[a]>0)&(gt[b]>0)&(gt[a]!=gt[b])&ok[a]&ok[b]
            touches.update(tuple(sorted(pair)) for pair in np.unique(np.column_stack((gt[a][eligible],gt[b][eligible])),axis=0))
        def balanced(name,pairs,target,eligible):
            buckets={}
            for i in np.flatnonzero(eligible):
                a,b=pairs[i] if pairs.shape[1]==2 else (pairs[i,0],pairs[i,0])
                vox=max(volume_sizes.get(l[a],1),volume_sizes.get(l[b],1))
                # Local size bins are used for relationship tasks only.
                size=int(np.log2(vox))//3 if pairs.shape[1]==2 else 0
                buckets.setdefault(size,[[],[]])[int(target[i])].append(i)
            take=[]
            for neg,pos in buckets.values():
                n=min(len(neg),len(pos),32)
                if n:take.extend(np.r_[rng.choice(neg,n,False),rng.choice(pos,n,False)])
            if take:
                take=np.array(take,int)
                X=pairs[take]; y=target[take].astype(int)
                tasks[name]=X,y
                selected=l[X]
                with (WORK/'RELATION_SAMPLE_MANIFEST.csv').open('a',newline='') as f:
                    wri=csv.writer(f)
                    if not f.tell():wri.writerow(['volume','z','y','x','task','a','b','label','gt_a','gt_b'])
                    for j,pr in enumerate(X):
                        wri.writerow([key,int(z),int(y0),int(x0),name,int(pr[0]),int(pr[-1]),int(y[j]),int(selected[j,0]),int(selected[j,-1])])
        y0,x0=y,x
        balanced('foreground',ids.ravel()[:,None],l>0,valid.ravel())
        for task,a,b in [('contact',ids[:,:,:-1],ids[:,:,1:]),('same_instance',ids[:,:,:-2],ids[:,:,2:]),
                          ('cross_z',ids[0,:,:-1],ids[1,:,1:])]:
            a,b=a.ravel(),b.ravel()
            same=l[a]==l[b];okpair=(l[a]>0)&(l[b]>0)
            if task=='contact':
                okpair &= same|np.array([tuple(sorted((l[i],l[j]))) in touches for i,j in zip(a,b)])
            balanced(task,np.column_stack((a,b)),same,okpair)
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
            for scale in (256,128,129):
                t=x if scale==256 else F.interpolate(x,(128,128),mode='bilinear',align_corners=False,antialias=True)
                if scale==129:t=F.interpolate(t,(256,256),mode='bilinear',align_corners=False)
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
                for scale in (256,128,129):
                    valid=data(scale,[k])
                    if valid is None:continue
                    X,y=valid;p=classifier.predict_proba(X)[:,1]
                    row=dict(model=model,layer=layer,task=task,scale=scale,volume=k,n=len(y),
                             AUROC=roc_auc_score(y,p),AP=average_precision_score(y,p),random_AUROC=.5,random_AP=float(y.mean()),
                             precision=precision_score(y,p>=.5,zero_division=0),
                             recall=recall_score(y,p>=.5,zero_division=0))
                    with (WORK/'RELATION_PROBE_V2.csv').open('a',newline='') as f:
                        w=csv.DictWriter(f,row)
                        if not f.tell():w.writeheader()
                        w.writerow(row)
    print('DONE',model,flush=True)
    del net,records
