"""Decode cached native probabilities. The scoring masks never generate predictions."""
from alignment import *
from skimage.segmentation import watershed
from skimage.measure import label
from scipy import ndimage as ndi
import zarr
sys.path.insert(0,str(D.parent/'routeA_3dflow_20261215'))
from oracle import VolumeScore,metrics
def stats(a):
    return np.percentile(a,[0,10,50,90,99,100]).tolist() if len(a) else []
def probs(p,gt):
    # Histogram ranking, with ties within each probability bin.
    h=np.zeros((2,65536),np.int64)
    for q,y in zip(p,gt):
        b=(q*65535).astype(np.int32)
        for k in [0,1]: h[k]+=np.bincount(b[(y>0)==k],minlength=65536)
    neg,pos=h.astype(float)
    tp=pos[::-1].cumsum()
    return dict(auc=float(pos@(neg.cumsum()-.5*neg)/pos.sum()/neg.sum()),
        ap=float((tp/np.maximum(1,tp+neg[::-1].cumsum()))@pos[::-1]/pos.sum()),
        p_in_out=[np.searchsorted(a.cumsum(),a.sum()*np.array([.01,.5,.95,.99])).tolist() for a in [pos,neg]])
def drop(ids,k):
    sizes=np.bincount(ids.ravel())
    ids[sizes[ids]<k]=0
def main(path):
    arm=path.name.split('_')[1]
    key,style=path.name.split('_',2)[2].rsplit('_',1)
    assert (path/'READY').exists()
    paths=json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())
    g=zarr.open_group(str(B.parent/'MitoVerse_data'/next(r['zarr'] for r in paths if r['volume_id']==key)),mode='r')
    assert 'mask' not in g
    gt=g['mito'][:]
    p,b=[np.load(path/(a+'.npy'),mmap_mode='r') for a in ['fg','edge']]
    summary=probs(p,gt)
    for mode in ['D0','D1','D4']:
        if mode=='D4':
            sup=p>.6
            seeds=label((p>.95)&(b<.5))
            drop(seeds,20)
            ids=watershed(-p.astype(np.float64),seeds,mask=sup)
            drop(ids,64)
            ids=label(ids,connectivity=1)
        if mode=='D0':
            sup=p>.5
            seeds=ndi.label((p>.8)&(b<.2))[0]
            ids=watershed(b-p,seeds,mask=sup,connectivity=1)
        if mode=='D1':drop(ids,128)
        s=VolumeScore()
        hits=set()
        for y,a,m in zip(gt,ids,seeds):
            s.add(y,a,None)
            v=(y>0)&(m>0)
            hits.update(np.unique(y[v].astype(np.int64)*2**32+m[v]).tolist())
        ct=__import__('collections').Counter(int(t>>32) for t in hits)
        predhit=__import__('collections').Counter(j for i,j in s.overlaps)
        gthit=__import__('collections').Counter(i for i,j in s.overlaps)
        row=metrics(s)
        row.update(summary,mode=mode,arm=arm,volume=key,style=style,gt_px=sum(s.gt.values()),support_px=int(sup.sum()),pred_px=sum(s.pred.values()),tp_pre=int(sup[gt>0].sum()),tp_post=sum(s.overlaps.values()),markers=len(np.unique(seeds))-1,gt_without_seeds=sum(ct[i]==0 for i in s.gt),seeds_per_gt=stats([ct[i] for i in s.gt]),fp_zero=sum(predhit[j]==0 for j in s.pred),split=sum(n>1 for n in gthit.values()),merge=sum(n>1 for n in predhit.values()),fragment_size=stats([s.pred[j] for j in s.pred]))
        for t,n in [('pre','support_px'),('post','pred_px')]:
            tp=row['tp_'+t]
            row['Dice_'+t]=2*tp/max(1,row[n]+row['gt_px'])
            row['Precision_'+t]=tp/max(1,row[n])
            row['Recall_'+t]=tp/row['gt_px']
        assert abs(row['Dice_post']-row['Dice3D'])<1e-6
        print(json.dumps(row,default=float),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
