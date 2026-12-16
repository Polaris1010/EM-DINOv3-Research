"""Paired F3 interventions with shared native-grid masking and size filters."""
import csv
import numpy as np
from scipy.ndimage import label
from skimage.segmentation import watershed
from v35_contact import contact

def append(file,row):
    with file.open('a',newline='') as f:
        writer=csv.DictWriter(f,row)
        if not f.tell():writer.writeheader()
        writer.writerow(row)

def native_volume(volume,maps,root,raw):
    from oracle import VolumeScore,metrics
    gt=np.empty(volume.shape,np.uint32)
    valid=np.empty(volume.shape,bool)
    boundary=np.empty(volume.shape,bool)
    _,h,w=volume.shape
    for z in range(volume.shape[0]):
        g,v,b=contact(raw,z,0,h,0,w)
        gt[z]=np.where(v,g,0);valid[z]=v;boundary[z]=b
    hist={}
    edges=np.linspace(0,1,4097)
    for name in ('contact','foreground_noncontact','background'):
        count=np.zeros(4096,np.int64)
        for z in volume.score_indices:
            sel=(boundary[z] if name=='contact' else ((gt[z]>0)&~boundary[z]) if name=='foreground_noncontact' else (gt[z]==0))
            count+=np.histogram(maps[1,z][sel&valid[z]],edges)[0]
        hist[name]=count
    pos=hist['contact'];neg=hist['foreground_noncontact']
    tp=np.cumsum(pos[::-1]);fp=np.cumsum(neg[::-1]);precision=tp/np.maximum(1,tp+fp)
    auc=float(np.trapz(np.r_[0,tp/max(1,tp[-1])],np.r_[0,fp/max(1,fp[-1])])) if hasattr(np,'trapz') else float(np.trapezoid(np.r_[0,tp/max(1,tp[-1])],np.r_[0,fp/max(1,fp[-1])]))
    q=lambda counts,p:float(edges[np.searchsorted(np.cumsum(counts),p*sum(counts))]) if sum(counts) else None
    append(root/'F3_BOUNDARY_CALIBRATION.csv',dict(volume=volume.key,AUROC=auc,
         AP=float(np.sum(precision*pos[::-1])/max(1,pos.sum())),precision_at_05=float(precision[2047]),
         recall_at_05=float(tp[2047]/max(1,tp[-1])),positive=int(pos.sum()),negative=int(neg.sum()),
         **{f'{name}_p{round(p*100)}':q(c,p) for name,c in hist.items() for p in (.1,.5,.9,.99)}))
    pr_fg=(maps[0]>.5)&valid
    true_fg=gt>0
    for quad,fg,b in [('O0',true_fg,boundary),('O1',true_fg,maps[1]),('O2',pr_fg,boundary),('O3',pr_fg,maps[1])]:
        core=fg&(b<.5)
        markers,n=label(core)
        cc,cc_count=label(fg)
        unseeded=cc_count-len(np.unique(cc[core]))
        del cc
        pred=watershed(np.asarray(b,dtype='float32'),markers,mask=fg)
        del markers
        size=np.bincount(pred.ravel())
        remove=size<128;remove[0]=False
        overlapped=set()
        for z in volume.score_indices:overlapped.update(map(int,np.unique(pred[z][gt[z]>0])))
        for minimum in (0,128):
            s=VolumeScore();tpix=ppix=gpix=0
            for z in volume.score_indices:
                x=pred[z]
                if minimum:x=np.where(remove[x],0,x)
                g=gt[z];s.add(g,x,valid[z])
                ppix+=int(np.count_nonzero(x));gpix+=int(np.count_nonzero(g))
                tpix+=int(np.count_nonzero((x>0)&(g>0)))
            q=metrics(s);a=q['AP50_3D'];rq=2*a/(1+a)
            append(root/'F3_ORACLE_DECOMPOSITION.csv',dict(volume=volume.key,quadrant=quad,min_voxels=minimum,
                markers=n,unseeded=unseeded,removed=int(remove.sum()) if minimum else 0,
                removed_voxels=int(size[remove].sum()) if minimum else 0,
                removed_with_overlap=sum(remove[j] for j in overlapped if j) if minimum else 0,
                precision=tpix/max(1,ppix),recall=tpix/max(1,gpix),
                SQ=q['PQ3D']/rq if rq else 0,RQ=rq,
                zero_overlap_fp=len(s.pred)-len({j for i,j in s.overlaps}),
                complete_fn=len(s.gt)-len({i for i,j in s.overlaps}),**q))
        del pred

