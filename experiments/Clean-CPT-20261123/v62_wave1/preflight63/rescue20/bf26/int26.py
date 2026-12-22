from real_fusion import *
original_loader=load_enc
import sys,math
from collections import Counter
name,key=sys.argv[1:]
root=Path('rescue20')
dest=root/'post21'/(name+'_'+key)
hist=name in ('N0','N2')
run=Path('v63_'+name+'_2k') if hist else root/name
sys.argv=['score',key,str(dest),str(run),'on']
def load_enc(model,out):
    if name_global not in ('FG1_C00_30k','FG1_sqrtN_30k','FG1_C01-aug_30k'):return original_loader(model,out)
    import wave_train_v1 as wave
    wave.ROOT=out
    _,build,_,info=wave.configure('P0','cellpose')
    net,_=build('cellpose')
    name='C01-aug' if name_global=='FG1_C01-aug_30k' else 'C00' if name_global=='FG1_C00_30k' else 'C00-sqrtN'
    folder=(root if name=='C00-sqrtN' else Path('w2_b') if name=='C01-aug' else Path('w2_b'))/name/'formal/checkpoints/step000030000'
    path=folder/'teacher_backbone.pth'
    h=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
    assert h==json.loads((folder/'COMPLETE.json').read_text())['teacher_sha256']
    net.enc.load_state_dict(torch.load(path,map_location='cpu',mmap=True,weights_only=True)['backbone'],strict=True)
    print(name,h)
    return net.enc.requires_grad_(False).eval()
sys.path.insert(0,str(W))
import sys
from scipy import ndimage as ndi
from skimage.segmentation import watershed
import zarr,itertools
sys.path.insert(0,str(D.parent/'routeA_3dflow_20261215'))
from oracle import VolumeScore,metrics
def starts(n,p):
    assert n>=p
    return np.rint(np.linspace(0,n-p,1+int(np.ceil((n-p)/(p*.5))))).astype(int)
@torch.inference_mode()
def main(key,out):
    out.mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(.78)
    arm=sys.argv[3]
    cnn=base()
    cnn.decoder.deep_supervision=False
    model=cnn
    if arm!='raw':
        run=Path(arm)
        arm='N2'
        import hashlib
        src=root/'FG1_BF26_10k'
        assert json.loads((src/'DONE.json').read_text())['actual']==10000
        ck=next(src.glob('results/**/checkpoint_final.pth'))
        with ck.open('rb') as f: sha=hashlib.sha256()
        with ck.open('rb') as f:
            for b in iter(lambda:f.read(8388608),b''):sha.update(b)
        sha=sha.hexdigest()
        c=torch.load(ck,map_location='cpu',weights_only=False,mmap=True)
        tr=[json.loads(x) for x in (src/'results/retry_10k/trace.jsonl').open()]
        assert len(tr)==4000 and tr[-1]['actual']==10000 and tr[-1]['gates']==c['network_weights']['fusion.gates'].tolist()
        print('validated 10000',sha,flush=True)
        (out/'verified.sha256').write_text(sha)
        if arm!='N0':
            model=RealGeometry(cnn,load_enc(dict(N1='P0',N2='Clean-C0_100k',N3='Clean-C1_100k')[arm],out))
        state=c['network_weights']
        model.load_state_dict(state,strict=True)
        del state
    if sys.argv[4]=='off':model=model.cnn
    model.eval()
    t=time.time()
    im=np.load(dataset/(key+'.npy'),mmap_mode='r')[0]
    props=pickle.load((dataset/(key+'.pkl')).open('rb'))
    assert json.loads((pre/'nnUNetPlans.json').read_text())['transpose_forward']==[0,1,2]
    weight=np.ones(patch,np.float32)
    for axis,n in enumerate(patch):
        a=np.exp(-.5*((np.arange(n)-(n-1)/2)/(n/8))**2)
        shape=[1]*3;shape[axis]=n
        weight*=a.reshape(shape)
    sums=np.zeros((3,*im.shape),np.float32)
    count=np.zeros(im.shape,np.float32)
    coords=list(itertools.product(*[starts(n,p) for n,p in zip(im.shape,patch)]))
    print('volume',key,im.shape,len(coords))
    for i in range(0,len(coords),2):
        slices=[tuple(slice(a,a+p) for a,p in zip(v,patch)) for v in coords[i:i+2]]
        x=torch.from_numpy(np.stack([im[sl] for sl in slices])).cuda()[:,None]
        if sys.argv[4]=='inv':x=-x
        if sys.argv[4]=='low':x=x*.75
        with torch.autocast('cuda',dtype=torch.float16): y=model(x)
        assert y.shape==(len(x),3,*patch)
        for sl,val in zip(slices,y.float().cpu().numpy()):
            sums[(slice(None),*sl)]+=val*weight
            count[sl]+=weight
        if i%100==0:print(i,time.time()-t,torch.cuda.max_memory_reserved()/2**30)
    assert count.min()>0
    sums/=count
    del count
    assert np.isfinite(sums).all()
    shape=tuple(props['shape_before_cropping'])
    crop=tuple(props['shape_after_cropping_and_before_resampling'])
    offsets=[a for a,b in props['bbox_used_for_cropping']]
    assert all(b-a==n for (a,b),n in zip(props['bbox_used_for_cropping'],crop))
    # Linear interpolation of logits with voxel-center alignment in Z slabs.
    full=np.zeros(shape,np.float32)
    edge=np.zeros(shape,np.float32)
    ratio=np.array(im.shape)/np.array(crop)
    for z in range(0,crop[0],8):
        size=(min(8,crop[0]-z),*crop[1:])
        offset=(ratio-1)*.5+[ratio[0]*z,0,0]
        logits=np.stack([ndi.affine_transform(x,np.diag(ratio),offset,output_shape=size,order=1,mode='nearest') for x in sums])
        q=torch.from_numpy(logits).softmax(0).numpy()
        sl=tuple(slice(a,a+n) for a,n in zip(np.array(offsets)+[z,0,0],size))
        full[sl]=q[1]
        edge[sl]=q[2]
    del sums


    np.save(out/'fg.npy',full);np.save(out/'edge.npy',edge)
    (out/'READY').touch()
name_global=name
def collect(score,out):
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
    return row

def score():
    import csv
    from skimage.measure import label
    paths=json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())
    row=next(x for x in paths if x['volume_id']==key)
    g=zarr.open_group(str(B.parent/'MitoVerse_data'/row['zarr']),mode='r')
    spacing=list(g.attrs.asdict()['mitoverse']['voxel_nm'])[::-1]
    assert spacing==row['spacing_zyx_nm'] and min(spacing)>0
    vv=float(np.prod(spacing))
    p,b=[np.load(dest/(n+'.npy'),mmap_mode='r') for n in ['fg','edge']]
    truth=g['mito']
    def drop(ids,k):
        sizes=np.bincount(ids.ravel());ids[sizes[ids]<k]=0
    def measure(ids):
        s=VolumeScore()
        for z in range(len(ids)):s.add(truth[z],ids[z],None)
        return collect(s,dest)
    path=dest/'metrics.csv'
    with path.open('x') as fp:
        grid=[(.6,.95),(.55,.95),(.65,.95),(.6,.90),(.6,.975)]
        if True:grid=grid[:1]
        for fg,th in grid:
            seeds=label((p>th)&(b<.5));drop(seeds,20)
            ids=watershed(-p.astype(np.float64),seeds,mask=p>fg)
            del seeds
            drop(ids,64);ids=label(ids,connectivity=1)
            for vol in [0,1000000,4000000,9000000]:
                k=math.ceil(vol/vv)
                if vol:drop(ids,k)
                x=measure(ids)
                if vol==0:
                    base=x
                    if (fg,th)==grid[0]:
                        if hist or name in ('FG1_C00_30k','FG1_C01-aug_30k'):
                            ref=json.loads(((root/(name+'_'+key) if hist else run/key)/'D4.json').read_text())
                            assert all(abs(x[y]-ref[y])<1e-8 for y in ('PQ3D','Dice3D'))
                        (dest/'D4_full.json').write_text(json.dumps(x))
                        w=csv.DictWriter(fp,fieldnames=list(x)+['fg','seed','voxel_nm3','filter_nm3','extra_min_voxels']+['delta_'+y for y in ('PQ3D','RQ','AP50','AP75','FP')]);w.writeheader()
                w.writerow(dict(x,fg=fg,seed=th,voxel_nm3=vv,filter_nm3=vol,extra_min_voxels=k,**{'delta_'+y:x[y]-base[y] for y in ('PQ3D','RQ','AP50','AP75','FP')}));fp.flush()
                print(name,key,fg,th,vol,x['PQ3D'],flush=True)
            del ids
    (dest/'COMPLETE').touch()
torch.set_num_threads(2)
dest.parent.mkdir(exist_ok=True)
if name=='FG1_mid2k25':
    dest.mkdir()
    orig=root/'post21'/('FG1_CleanC0_100k_10k_at2k_'+key)
    assert (orig/'COMPLETE').exists()
    for n in ['fg.npy','edge.npy']:(dest/n).symlink_to((orig/n).resolve())
elif not (dest/'READY').exists():main(key,dest)
score()
