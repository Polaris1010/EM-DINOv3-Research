"""Construct an expanded frozen probe runner with matched, audited sampling."""
from pathlib import Path
D=Path(__file__).resolve().parent
p=D/'relation_probe.py'
s=p.read_text(encoding='utf8')
s=s.replace("D=Path(__file__).resolve().parent","WORK=Path(__file__).resolve().parent\nD=WORK.parent")
s=s.replace("wave.ROOT=D/'probe_runs'","wave.ROOT=WORK/'probe_runs'")
s=s.replace("np.linspace(1,depth-2,12,dtype=int)","np.unique(np.linspace(1,depth-2,48,dtype=int))")
a=s.index('        tasks={}')
b=s.index('print(\'fixed_windows\'',a)
s=s[:a]+'''        tasks={}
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
'''+s[b:]
s=s.replace("for scale in (256,128):","for scale in (256,128,129):")
s=s.replace("t=x if scale==256 else F.interpolate(x,(scale,scale),mode='bilinear',align_corners=False,antialias=True)","t=x if scale==256 else F.interpolate(x,(128,128),mode='bilinear',align_corners=False,antialias=True)\n                if scale==129:t=F.interpolate(t,(256,256),mode='bilinear',align_corners=False)")
s=s.replace("(D/'RELATION_PROBE.csv')","(WORK/'RELATION_PROBE_V2.csv')")
s=s.replace("AUROC=roc_auc_score(y,p),AP=average_precision_score(y,p),","AUROC=roc_auc_score(y,p),AP=average_precision_score(y,p),random_AUROC=.5,random_AP=float(y.mean()),")
compile(s,'v35_probe.py','exec')
(D/'v35_probe.py').write_text(s,encoding='utf8')
