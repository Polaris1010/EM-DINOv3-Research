"""Native grid BCD evaluation. Read only original nnUNet inputs and topology.VolumeScore."""
from pathlib import Path
import os,sys,json,math,time,itertools,pickle,csv
from collections import Counter
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.measure import label
import zarr
R=Path(__file__).resolve().parent
D=Path.cwd().parent
B=D.parents[2]
sys.path.insert(0,str(D.parent/'routeA_3dflow_20261215'))
from oracle import VolumeScore
val=('jiang25_vol2','muller21_high_c1')
models=('N0_BCD_ME2CEM_10k', 'P0_FG1_BCD_ME2CEM_10k', 'CleanC0_FG1_BCD_ME2CEM_10k','N2_FG0_BCD_ME2CEM_10k')
grid=list(itertools.product((.5,.7,.85),(.3,.5),(.25,.4,.55),(.5,.6)))
py='me2-pyra_test01'
def dump(path,row):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(row,allow_nan=False,default=lambda a:a.item(),indent=2))
    tmp.replace(path)
def read(path):return json.loads(path.read_text())
def collect(score,name,key):
    from oracle import sparse,maximum_bipartite_matching
    import numpy as np
    m=score.result()
    g,p,h=score.gt,score.pred,score.overlaps
    gi={v:i for i,v in enumerate(sorted(g))}
    pi={v:i for i,v in enumerate(sorted(p))}
    pairs=[(gi[i],pi[j]) for (i,j),n in h.items() if 3*n>=g[i]+p[j]]
    hit=set()
    if pairs:
        rows,cols=zip(*pairs)
        graph=sparse.csr_matrix((np.ones(len(rows),np.uint8),(rows,cols)),shape=(len(g),len(p)))
        keys=sorted(p)
        hit={keys[int(j)] for j in maximum_bipartite_matching(graph,perm_type="column") if j>=0}
    tp=len(hit)
    rq=2*tp/(len(g)+len(p)) if g or p else 1.
    sq=m['PQ3D']/rq if rq else 0.
    def mult(axis):return sum(n>=2 for n in Counter(pair[axis] for pair in h).values())
    row=dict(model=name,volume=key,Dice3D=m['Dice3D'],PQ3D=m['PQ3D'],SQ=sq,RQ=rq,TP=tp,FP=len(p)-tp,FN=len(g)-tp,
             Merge=mult(1),Split=mult(0),FP_lt1000=sum(p[k]<1000 for k in p.keys()-hit),FP_lt128=sum(p[k]<128 for k in p.keys()-hit))
    for t in ['50','75']:
        ap=m['AP'+t+'_3D']
        row['AP'+t]=ap;row['F1_'+t]=2*ap/(1+ap)
    row['IoU3D']=row['Dice3D']/(2-row['Dice3D'])
    row['MAE']=abs(row['FP']-row['FN'])
    return row



def drop(a,k):
    size=np.zeros(int(a.max())+1,dtype='i8')
    for sl in a:size+=np.bincount(sl.ravel(),minlength=len(size))
    for sl in a:sl[size[sl]<k]=0
def bounded_bcd(p,seeds,support):
    # Same skimage kernel, marker order and global 6-neighborhood; allocate padded buffers once.
    from skimage.segmentation import _watershed as w
    dims=tuple(n+2 for n in p.shape)
    image=np.zeros(dims,np.float64);mask=np.zeros(dims,np.int8);out=np.zeros(dims,np.int32)
    for z in range(len(p)):
        core=(z+1,slice(1,-1),slice(1,-1))
        image[core]=-p[z]
        mask[core]=support[z]
        out[core]=seeds[z]*mask[core]
    connectivity,offset=w._validate_connectivity(3,1,None)
    neighbors=w._offsets_to_raveled_neighbors(dims,connectivity,center=offset)
    strides=np.array(image.strides,dtype=np.intp)//image.itemsize
    loc=np.flatnonzero(out)
    w._watershed_cy.watershed_raveled(image.ravel(),loc,neighbors,mask.ravel(),strides,0.,out.ravel(),False)
    return out[1:-1,1:-1,1:-1].copy()

def bridges(gt,seed,k):
    ids=set();bridged=set()
    for z in range(0,len(gt),12):
        end=min(z+12,len(gt));s=slice(z,end+1);a=gt[s]
        for ax in range(3):
            l=[slice(0,end-z),slice(None),slice(None)];r=l.copy()
            l[ax]=slice(None,-1);r[ax]=slice(1,None)
            l,r=tuple(l),tuple(r)
            q=(a[l]>0)&(a[r]>0)&(a[l]!=a[r])
            if not q.any():continue
            x=np.sort(np.stack((a[l][q],a[r][q]),1),axis=1)
            hit=(seed[s][l][q]>0)&(seed[s][l][q]==seed[s][r][q])
            ids.update(map(tuple,x.tolist()));bridged.update(map(tuple,x[hit].tolist()))
    assert len(ids)==dict(jiang25_vol2=210,muller21_high_c1=266)[k]
    return dict(contact_pairs=len(ids),cross_pairs=len(bridged),cross_rate=len(bridged)/len(ids))
def reconstruct(probs,t,spacing,gt=None,k=None):
    b,c,d=probs
    fg,ce,dd,mask=t
    support=b>mask;core=np.empty_like(support)
    for z in range(len(b)):core[z]=(b[z]>fg)&(c[z]<ce)&(d[z]>dd)
    seed,n=ndi.label(core,structure=np.ones((3,3,3)),output=np.int32)
    del core
    drop(seed,20)
    stats=bridges(gt,seed,k) if gt is not None else {}
    # watershed itself excludes markers outside its mask, just like skimage.
    ids=bounded_bcd(d,seed,support)
    del seed,support
    import cc3d
    ids=cc3d.connected_components(ids,connectivity=6,out_dtype=np.uint32)
    v=math.ceil(15000000/float(np.prod(spacing)))
    drop(ids,v)
    stats['min_voxels']=v
    return ids,stats
def score(probs,t,name,key,spacing,truth,valid):
    ids,stats=reconstruct(probs,t,spacing,truth if key in val and False else None,key)
    s=VolumeScore()
    for z in range(len(ids)):
        v=None if valid is None else np.asarray(valid[z])>0
        if v is not None and not v.any():continue
        s.add(np.array(truth[z],copy=True),ids[z],v)
    return dict(collect(s,name,key),**stats,steps=10000 if name.endswith('10k') else 6000,thresholds=t,spacing=spacing)
def check():
    import cc3d
    for i in range(4):
        rng=np.random.default_rng(i)
        d=rng.random((10,20,21),dtype=np.float32)
        support=rng.random(d.shape)>.3
        seed=ndi.label(d>.98)[0]
        np.testing.assert_array_equal(bounded_bcd(d,seed,support),watershed(-d.astype(float),seed,mask=support))
    print('native BCD watershed equivalence PASS')
def internal(name,key):
    assert name in models and key in val
    dest=R/'internal'/name/key
    probs=[np.load(dest/(x+'.npy'),mmap_mode='r') for x in 'bcd']
    row=next(x for x in read(D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json') if x['volume_id']==key)
    g=zarr.open_group(str(B.parent/'MitoVerse_data'/row['zarr']),mode='r')
    spacing=list(g.attrs.asdict()['mitoverse']['voxel_nm'])[::-1]
    assert spacing==row['spacing_zyx_nm'] and 'mask' not in g
    truth=g['mito'][:]
    for i,t in enumerate(grid):
        path=dest/f'grid_{i}.json'
        if not path.exists():
            row=score(probs,t,name,key,spacing,truth,None)
            print(i,row,flush=True);dump(path,row)
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:internal(*sys.argv[1:])
