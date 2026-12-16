"""Continuous synthetic perturbations of GT relationships on fixed development ROIs."""
import csv, json, sys, time
from pathlib import Path
from importlib.metadata import version
import numpy as np
import zarr
from scipy import ndimage as nd, sparse
from skimage.segmentation import watershed
import bioimage_cpp as bic

D=Path.cwd()
P=D.parent/'routeA_3dflow_20261215'
sys.path.insert(0,str(P))
from oracle import VolumeScore,metrics

def read(name):
    return list(csv.DictReader((P/name).open()))

def components(n, edges):
    return sparse.csgraph.connected_components(sparse.coo_matrix(
        (np.ones(len(edges)), edges.T),shape=(n,n)),directed=False)[1]

def test(key,gt,valid):
    rng=np.random.default_rng(20261015)
    fg0=(gt>0)&valid
    print('START',key,flush=True)
    for case in ('ideal','weak_pos','weak_neg','white','smooth','missing','one','combined'):
        fg=fg0.copy()
        if case=='combined':
            fg=(fg&(rng.random(gt.shape)>.05))|(nd.binary_dilation(fg)&~fg&(rng.random(gt.shape)<.05)&valid)
        coord=np.argwhere(fg)
        n=len(coord)
        if not n:continue
        index=np.full(gt.shape,-1)
        index[fg]=np.arange(n)
        def edges(step):
            result=[]
            for axis in range(3):
                lo=tuple(slice(None,-step) if j==axis else slice(None) for j in range(3))
                hi=tuple(slice(step,None) if j==axis else slice(None) for j in range(3))
                exists=fg[lo]&fg[hi]
                result.append(np.column_stack((index[lo][exists],index[hi][exists])))
            return np.concatenate(result)
        near=edges(1); far=edges(4)
        labels=gt[fg]
        u,v=near.T
        observed=(labels[u]>0)&(labels[v]>0)
        same=(labels[u]==labels[v])&observed
        cross=(labels[u]!=labels[v])&observed
        q=np.where(same,.95,.05)
        if case=='weak_pos':q[same]-=.4*rng.random(same.sum())
        if case=='weak_neg':q[cross]+=.65*rng.random(cross.sum())
        if case in ('white','combined'):q+=rng.normal(0,.2,len(q))
        center=np.array(gt.shape)//2
        patch=np.max(abs(coord-center),axis=1)<=4
        if case=='smooth':
            noise=nd.gaussian_filter(rng.normal(size=gt.shape),2)
            q+=.2*noise[tuple(coord[u].T)]/max(noise.std(),1e-8)
        if case=='missing':observed&=~(patch[u]|patch[v])
        if case=='one' and cross.any():q[np.flatnonzero(cross)[0]]=.999
        q=np.clip(q,0,1)
        attract=observed&(q>=.7)
        repel=observed&(q<=.3)
        assert not np.any(attract&repel)
        uu,vv=far.T
        lifted=(labels[uu]>0)&(labels[vv]>0)&(labels[uu]!=labels[vv])
        if case=='missing':lifted&=~(patch[uu]|patch[vv])
        attractive=near[attract]
        short_mutex=near[repel]
        long_mutex=far[lifted]
        # Explicit GT contact boundary, generated independently of affinity scores.
        boundary=np.zeros(gt.shape,bool)
        for axis in range(3):
            lo=tuple(slice(None,-1) if j==axis else slice(None) for j in range(3))
            hi=tuple(slice(1,None) if j==axis else slice(None) for j in range(3))
            contact=fg0[lo]&fg0[hi]&(gt[lo]!=gt[hi])
            boundary[lo]|=contact
            boundary[hi]|=contact
        b=boundary.astype('float32')*.9+.05
        if case in ('weak_pos','white','combined'):
            b+=rng.normal(0,.2,b.shape)
        if case=='weak_neg':b[boundary]-=.65*rng.random(boundary.sum())
        if case=='missing':b[tuple(coord[patch].T)]=.5
        if case=='smooth':
            noise=nd.gaussian_filter(rng.normal(size=b.shape),2)
            b+=.2*noise/max(noise.std(),1e-8)
        if case=='one' and boundary.any():b.flat[np.flatnonzero(boundary)[0]]=0
        for method in ('F2a','F2b-corrected','F2c-corrected','MWS','F3-independent'):
            t=time.perf_counter()
            if method=='F3-independent':
                pred=watershed(b,nd.label(fg&(b<.5))[0],mask=fg)
            else:
                p=np.zeros(gt.shape,'int32')
                if method=='F2a':c=components(n,attractive)
                elif method=='MWS':
                    graph=bic.graph.UndirectedGraph.from_edges(n,attractive.astype('uint64'))
                    assert np.array_equal(graph.uv_ids(),attractive.astype('uint64'))
                    mutex=np.concatenate((short_mutex,long_mutex)).astype('uint64')
                    c=bic.graph.mutex_watershed.mutex_watershed_clustering(graph,q[attract].astype('float32'),mutex,np.r_[1-q[repel],np.full(len(long_mutex),.9)].astype('float32'))
                    _,c=np.unique(c,return_inverse=True)
                else:
                    # Historical component-pair veto with premerge removed. Fixed local
                    # baseline checks explicit repulsions between nodes before CC.
                    mutex=short_mutex if method=='F2b-corrected' else np.concatenate((short_mutex,long_mutex))
                    a=np.sort(attractive,axis=1); r=np.sort(mutex,axis=1)
                    c=components(n,attractive[~np.isin(a[:,0]*n+a[:,1],r[:,0]*n+r[:,1])])
                p[fg]=c+1
                pred=p
            elapsed=time.perf_counter()-t
            score=VolumeScore()
            for g,p,m in zip(gt,pred,valid):score.add(g,p,m)
            result=metrics(score)
            g,p=len(score.gt),len(score.pred)
            tp=round(result['AP50_3D']*(g+p)/(1+result['AP50_3D']))
            rq=2*tp/max(g+p,1)
            merges=np.unique([j for _,j in score.overlaps],return_counts=True)[1]
            row=dict(roi=key,case=case,method=method,valid_voxels=int(valid.sum()),
                     positives=int(same.sum()),contacts=int(cross.sum()),invalid_near=int((~observed).sum()),
                     weak_near=int((observed&~attract&~repel).sum()),
                     missed_positive=int((same&~attract).sum()),wrong_attraction=int((attract&cross).sum()),
                     wrong_repulsion=int((repel&same).sum()),gt_boundary=int(boundary.sum()),
                     wrong_boundary=int(((b>=.5)!=boundary)[valid].sum()),
                     merges=int((merges>1).sum()),RQ=rq,SQ=result['PQ3D']/rq if rq else 0,
                     seconds=elapsed,**result)
            with open('ROBUST_CONTINUOUS.csv','a',newline='') as f:
                writer=csv.DictWriter(f,row)
                if not f.tell():writer.writeheader()
                writer.writerow(row)
    print('DONE',key,flush=True)

print('bioimage-cpp',version('bioimage-cpp'),'MIT',flush=True)
for a in json.loads((P/'01_SPACING_MANIFEST.json').read_text()):
 if a['split'] not in ('train','val'):continue
 k=a['volume_id'];v=zarr.open_group(str(D.parents[3]/'MitoVerse_data'/a['zarr']),mode='r')
 y=v['mito'][:];valid=v['mask'][:]!=0 if 'mask' in v else np.ones(y.shape,bool);y[~valid]=0
 labs=np.unique(y);assert labs[0]==0
 keys=[]
 keys+=[([int(r['id1']),int(r['id2'])],k+'_pair') for r in read('03_CONTACT_PAIRS.csv') if r['volume']==k and r['method']=='F0']
 for ids,name in keys:
    m=np.isin(y,ids);box=nd.find_objects(m.astype('u1'))[0]
    sl=tuple(slice(max(0,b.start-2),b.stop+2) for b in box)
    test(name,np.where(m[sl],y[sl],0),valid[sl]);del m
 best=0
 for center in np.linspace(0.2,.8,7):
    sl=tuple(slice(int(t*n)-h,int(t*n)+h) for t,n,h in zip([center,.5,.5],y.shape,[10,48,48]))
    count=len(np.unique(y[sl]))
    if count>best:best=count;crop=sl
 if best>=4:test(k+'_dense_truncated',y[crop],valid[crop])
 del y,valid
print('FINISHED')
