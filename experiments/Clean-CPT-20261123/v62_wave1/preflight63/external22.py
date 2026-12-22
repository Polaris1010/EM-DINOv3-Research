from real_fusion import *
original_loader=load_enc
import sys,math
from collections import Counter
name,key=sys.argv[1:]
root=Path('rescue20')
dest=root/'external22'/(name+'_'+key)
hist=name in ('N0','N2')
run=Path('v63_'+name+'_2k') if hist else root/name
sys.argv=['score',key,str(dest),str(run),'on']
def load_enc(model,out):
    if name_global not in ('FG1_C00_30k','FG1_sqrtN_30k'):return original_loader(model,out)
    import wave_train_v1 as wave
    wave.ROOT=out
    _,build,_,info=wave.configure('P0','cellpose')
    net,_=build('cellpose')
    name='C00' if name_global=='FG1_C00_30k' else 'C00-sqrtN'
    folder=(root if name=='C00-sqrtN' else Path('w2_b'))/name/'formal/checkpoints/step000030000'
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
        meta=json.loads((run/'DONE.json').read_text())
        arm=meta['arm']
        assert meta['actual']==(10000 if name.endswith('10k') else 2000)
        if arm!='N0':
            model=RealGeometry(cnn,load_enc(dict(N1='P0',N2='Clean-C0_100k',N3='Clean-C1_100k')[arm],out))
        state=torch.load(next(run.glob('results/**/checkpoint_final.pth')),map_location='cpu',weights_only=False)['network_weights']
        model.load_state_dict(state,strict=True)
        del state
    if sys.argv[4]=='off':model=model.cnn
    model.eval()
    t=time.time()
    im,props=prepare()
    orig=im.shape
    pads=[(max(0,p-n)//2,max(0,p-n)-max(0,p-n)//2) for n,p in zip(orig,patch)]
    if any(sum(v) for v in pads):im=np.pad(im,pads)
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
    sums=sums[(slice(None),)+tuple(slice(a,a+n) for (a,b),n in zip(pads,orig))]
    shape=tuple(props['shape_before_cropping'])
    crop=tuple(props['shape_after_cropping_and_before_resampling'])
    offsets=[a for a,b in props['bbox_used_for_cropping']]
    assert all(b-a==n for (a,b),n in zip(props['bbox_used_for_cropping'],crop))
    # Linear interpolation of logits with voxel-center alignment in Z slabs.
    full=np.zeros(shape,np.float32)
    edge=np.zeros(shape,np.float32)
    ratio=np.array(orig)/np.array(crop)
    for z in range(0,crop[0],8):
        size=(min(8,crop[0]-z),*crop[1:])
        offset=(ratio-1)*.5+[ratio[0]*z,0,0]
        logits=np.stack([ndi.affine_transform(x,np.diag(ratio),offset,output_shape=size,order=1,mode='nearest') for x in sums])
        q=torch.from_numpy(logits).softmax(0).numpy()
        sl=tuple(slice(a,a+n) for a,n in zip(np.array(offsets)+[z,0,0],size))
        full[sl]=q[1]
        edge[sl]=q[2]
    del sums


    return full,edge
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


front=B/'frontier_baselines_20261202'
sys.path.append(str(front/'envs/nnunet/lib/python3.11/site-packages'))
sys.path.insert(0,str(front))
import frontier_eval as fe,bench_inputs as bi
import csv,statistics,fcntl
from skimage.measure import label
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
torch.set_num_threads(2)
manifest=json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())
item=next(x for x in manifest if x['volume_id']==key and x['split']=='test')
shape=tuple(item['native_shape'])
spacing=item['spacing_zyx_nm']
assert min(spacing)>0
valid=None
if item['dataset']=='MB1':
    ds='mb1'
    r=next(x for x in bi.read(bi.MB/'MB1_benchmark_manifest.json')['entries'] if x['id']==key)
    assert r['dataset']!='TEM-100' and tuple(r['shape_zyx'])==shape
    raw,truth=[bi.Planes(r[k],shape) for k in ('image_path','label_path')]
    provenance=item['source']
else:
    ds='me2'
    data=B.parent/'MitoVerse_data'
    row=next(x for x in json.loads((data/'splits/mitoem2.0.json').read_text())['volumes'] if x['split']=='test' and x['id']==key)
    g=zarr.open_group(str(data/row['zarr']),mode='r')
    raw,truth=g['img'],g['mito']
    assert raw.shape==truth.shape==shape
    spacing=list(g.attrs.asdict()['mitoverse']['voxel_nm'])[::-1]
    assert len(spacing)==3 and min(spacing)>0
    provenance='zarr mitoverse.voxel_nm'
    if 'mask' in g:valid=g['mask']
    assert not key.startswith('han24') or valid is not None
def prepare():
    cache=dest.parent/('input_'+key)
    cache.mkdir(exist_ok=True)
    with (cache/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (cache/'ready').exists():
            print('prepare',shape,spacing,provenance)
            a=np.empty((1,*shape),dtype=np.asarray(raw[0]).dtype)
            for i in range(shape[0]):a[0,i]=raw[i]
            pm=PlansManager(str(pre/'nnUNetPlans.json'))
            assert pm.transpose_forward==[0,1,2]
            props=dict(spacing=[float(v)*1e-6 for v in spacing])
            im,seg=DefaultPreprocessor(verbose=False).run_case_npy(a,None,props,pm,pm.get_configuration('3d_fullres'),json.loads((pre/'dataset.json').read_text()))
            assert np.isfinite(im).all()
            np.save(cache/'x.npy',im[0])
            (cache/'props.json').write_text(json.dumps(props,default=lambda v:v.tolist()))
            (cache/'ready').touch()
    return np.load(cache/'x.npy',mmap_mode='r'),json.loads((cache/'props.json').read_text())
def drop(a,k):
    size=np.bincount(a.ravel())
    for sl in a:sl[size[sl]<k]=0
def execute():
    start=time.time()
    print('external',name,key,shape,spacing,provenance,flush=True)
    p,b=main(key,dest)
    assert p.shape==b.shape==shape
    seeds=label((p>.95)&(b<.5));drop(seeds,20)
    del b
    print('D4',int(seeds.max()))
    ids=watershed(-p.astype(np.float64),seeds,mask=p>.6)
    del seeds,p
    drop(ids,64)
    ids=label(ids,connectivity=1)
    s=VolumeScore();planes=[]
    for z in range(shape[0]):
        v=None if valid is None else np.asarray(valid[z])!=0
        if v is not None and not v.any():continue
        gt=np.asarray(truth[z])
        pr=ids[z]
        s.add(gt,pr,v)
        sem=fe.metrics.semantic(fe.metrics.confusion(pr>0,gt,v))
        if v is not None:gt,pr=np.where(v,gt,0),np.where(v,pr,0)
        r=fe.instance_repeat.score(gt,pr)
        planes.append(dict(z=z,dice=sem['dice'],iou=sem['iou'],PQ=r['PQ'],AP50=r['AP_50'],AP75=r['AP_75'],F1_50=r['F1_50'],F1_75=r['F1_75'],MAE=abs(r['n_gt']-r['n_pred'])))
    fe.write_csv(dest/'planes.csv',planes)
    row=collect(s,dest)
    for k in ['SQ','RQ','AP50','AP75','F1_50','F1_75']:row[k+'_3D']=row.pop(k)
    row.update({k:float(np.mean([r[k] for r in planes])) for k in planes[0] if k!='z'})
    row.update(split=ds,n=len(planes),spacing=spacing,provenance=provenance,seconds=time.time()-start)
    print(row)
    f=dest/'partial.json'
    f.write_text(json.dumps(row,allow_nan=False,default=lambda a:a.item()))
    f.replace(dest/'done.json')
execute()
