from real_fusion import *
original_loader=load_enc
import sys,math
from collections import Counter
name,key=sys.argv[1:]
root=Path('rescue20')
dest=root/'extra23'/'volumes'/(name+'_'+key)
hist=name in ('N0','N2')
run=Path('v63_'+name+'_2k') if hist else root/name
trajectory=name=='FG1_CleanC0_100k_10k_at2k'
if trajectory:run=root/'FG1_CleanC0_100k_10k'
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
        meta={'actual':2000,'arm':'N2'} if trajectory else json.loads((run/'DONE.json').read_text())
        arm=meta['arm']
        assert meta['actual']==(10000 if name.endswith('10k') else 2000)
        if arm!='N0':
            model=RealGeometry(cnn,load_enc(dict(N1='P0',N2='Clean-C0_100k',N3='Clean-C1_100k')[arm],out))
        state=torch.load((run/'iteration_2000.pth' if trajectory else next(run.glob('results/**/checkpoint_final.pth'))),map_location='cpu',weights_only=False)['network_weights']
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
pyra=key=='me2-pyra_test01'
if pyra:
    here=Path(__file__).resolve().parent
    import struct
    src=here.parents[3]/'clean_cpt_20261123/pyra_full_benchmark_20261130'
    prepared=json.loads((src/'prepared.json').read_text())
    raw=np.load(src/'raw_native_uint8.npy',mmap_mode='r')
    assert raw.shape==(500,4096,4096) and raw.dtype==np.uint8 and list(prepared['annotated_z'])==list(range(500))
    for file in ['gt','raw','mask']:
        with (src/(file+'.nii')).open('rb') as fp:
            assert struct.unpack_from('<3f',fp.read(128),80)==(8.,8.,30.)
    headers=json.loads((here.parents[3]/'frontier_baselines_20261202/pyra_backfill_20261202/label_memmap.json').read_text())
    def planes(k):
        h=headers[k];h['shape']=tuple(h['shape'])
        a=np.memmap(src/(k+'.nii'),mode='r',**h)
        return a.transpose(2,1,0) if prepared['transpose_xy'] else a.transpose(2,0,1)
    truth,valid=planes('gt'),planes('mask')
    assert truth.shape==valid.shape==raw.shape
    spacing=[30,8,8];shape=raw.shape;ds='me2';provenance='NIfTI pixdim XYZ 8 8 30 nm, raw/gt/mask checked'
else:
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
    cache=root/'external22'/('input_'+key)
    cache.mkdir(exist_ok=True)
    with (cache/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (cache/'ready').exists():
            print('prepare',shape,spacing,provenance)
            if pyra:
                from skimage.transform import resize
                from nnunetv2.preprocessing.resampling.default_resampling import compute_new_shape
                sp=[v*1e-6 for v in spacing]
                target=compute_new_shape(shape,sp,cfg['spacing'])
                assert cfg['resampling_fn_data_kwargs']==dict(is_seg=False,order=3,order_z=0,force_separate_z=None)
                hist=np.zeros(256,np.int64)
                lo=np.full(3,99999);hi=np.zeros(3,int)
                for i,a in enumerate(raw):
                    hist+=np.bincount(a.ravel(),minlength=256)
                    if a.any():
                        y,x=[np.flatnonzero(a.any(axis=j)) for j in (1,0)]
                        lo=np.minimum(lo,[i,y[0],x[0]]);hi=np.maximum(hi,[i+1,y[-1]+1,x[-1]+1])
                box=list(zip(lo,hi))
                crop=hi-lo
                target=compute_new_shape(crop,sp,cfg['spacing'])
                x=np.arange(256);mean=np.average(x,weights=hist);sd=np.sqrt(np.average((x-mean)**2,weights=hist))
                if tuple(crop)!=shape:
                    cut=raw[tuple(slice(a,b) for a,b in box)]
                    mean=cut.mean(dtype=np.float64)
                    sd=np.sqrt(sum(((z.astype('f8')-mean)**2).sum() for z in cut)/cut.size)
                im=np.lib.format.open_memmap(cache/'x.npy',mode='w+',dtype='f4',shape=tuple(target))
                last=-1
                for j in range(target[0]):
                    z=lo[0]+int((j+.5)*crop[0]/target[0])
                    if z!=last:
                        plane=raw[z,lo[1]:hi[1],lo[2]:hi[2]].astype('f4')
                        plane-=mean;plane/=max(sd,1e-8)
                        val=resize(plane,target[1:],order=3,mode='edge',anti_aliasing=False)
                        last=z
                    im[j]=val
                im.flush()
                props=dict(spacing=sp,shape_before_cropping=shape,bbox_used_for_cropping=box,shape_after_cropping_and_before_resampling=crop)
                (cache/'props.json').write_text(json.dumps(props,default=lambda v:v.tolist()))
                (cache/'ready').touch()
                return im,props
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
    assert pyra
    path=cache/'x.npy'
    with path.open('rb') as h:
        assert h.read(8)==b'\x93NUMPY\x01\x00'
        offset=10+int.from_bytes(h.read(2),'little')
        header=h.read(offset-10).decode('ascii').strip()
        assert header=="{'descr': '<f4', 'fortran_order': False, 'shape': (np.int64(938), np.int64(2849), np.int64(2849)), }",header
    assert offset==128 and path.stat().st_size==offset+938*2849*2849*4
    print('read-only cache layout verified')
    return np.memmap(path,mode='r',dtype='<f4',shape=(938,2849,2849),offset=offset),json.loads((cache/'props.json').read_text())
def drop(a,k):
    size=np.zeros(int(a.max())+1,dtype='i8')
    for sl in a:size+=np.bincount(sl.ravel(),minlength=len(size))
    for sl in a:sl[size[sl]<k]=0
def bounded_d4(p,seeds):
    # Same skimage kernel, marker order and global 6-neighborhood; allocate padded buffers once.
    from skimage.segmentation import _watershed as w
    dims=tuple(n+2 for n in p.shape)
    image=np.zeros(dims,np.float64);mask=np.zeros(dims,np.int8);out=np.zeros(dims,np.int32)
    for z in range(len(p)):
        core=(z+1,slice(1,-1),slice(1,-1))
        image[core]=-p[z]
        mask[core]=p[z]>.6
        out[core]=seeds[z]*mask[core]
    connectivity,offset=w._validate_connectivity(3,1,None)
    neighbors=w._offsets_to_raveled_neighbors(dims,connectivity,center=offset)
    strides=np.array(image.strides,dtype=np.intp)//image.itemsize
    loc=np.flatnonzero(out)
    w._watershed_cy.watershed_raveled(image.ravel(),loc,neighbors,mask.ravel(),strides,0.,out.ravel(),False)
    return out[1:-1,1:-1,1:-1].copy()
def test_d4():
    for seed in range(4):
        p=np.random.default_rng(seed).random((7,31,37),dtype=np.float32)
        if seed%2:p=np.round(p,2)
        markers=label(p>.91).astype(np.int32)
        ref=watershed(-p.astype(np.float64),markers,mask=p>.6)
        np.testing.assert_array_equal(ref,bounded_d4(p,markers))
    print('D4 identical on 4 small volumes')
test_d4()
def execute():
    start=time.time()
    print('external',name,key,shape,spacing,provenance,flush=True)
    p,b=main(key,dest)
    assert p.shape==b.shape==shape
    assert np.isfinite(p).all()
    if pyra:
        mask=p>.95
        for z in range(len(b)):mask[z]&=b[z]<.5
        seeds,n=ndi.label(mask,structure=np.ones((3,)*3),output=np.int32)
        del mask
    else:seeds=label((p>.95)&(b<.5))
    drop(seeds,20)
    del b
    print('D4',int(seeds.max()))
    if pyra:
        ids=bounded_d4(p,seeds)
    else:ids=watershed(-p.astype(np.float64),seeds,mask=p>.6)
    del seeds,p
    drop(ids,64)
    if pyra:
        import cc3d
        ids=cc3d.connected_components(ids,connectivity=6,out_dtype=np.uint32)
    else:ids=label(ids,connectivity=1)
    counts_full=np.zeros(int(ids.max())+1,dtype=np.int64)
    for sl in ids:counts_full+=np.bincount(sl.ravel(),minlength=len(counts_full))
    s=VolumeScore();planes=[]
    for z in range(shape[0]):
        v=None if valid is None else np.asarray(valid[z])>0
        if v is not None and not v.any():continue
        gt=np.array(truth[z],copy=True)
        pr=ids[z]
        s.add(gt,pr,v)
        sem=fe.metrics.semantic(fe.metrics.confusion(pr>0,gt,v))
        if v is not None:gt,pr=np.where(v,gt,0),np.where(v,pr,0)
        r=fe.instance_repeat.score(gt,pr)
        planes.append(dict(z=z,SQ=fe._decomposition['SQ'],RQ=fe._decomposition['RQ'],dice=sem['dice'],iou=sem['iou'],PQ=r['PQ'],AP50=r['AP_50'],AP75=r['AP_75'],F1_50=r['F1_50'],F1_75=r['F1_75'],MAE=abs(r['n_gt']-r['n_pred'])))
    fe.write_csv(dest/'planes.csv',planes)
    row=collect(s,dest)
    row['IoU3D']=row['Dice3D']/(2-row['Dice3D'])
    row['MAE3D']=abs(row['FP']-row['FN'])
    # Store sufficient statistics for locked physical minimum volume without exporting test masks.
    import pickle
    with (dest/'stats.pkl').open('wb') as fp:pickle.dump((s,counts_full),fp)
    for k in ['SQ','RQ','AP50','AP75','F1_50','F1_75']:row[k+'_3D']=row.pop(k)
    row.update({k:float(np.mean([r[k] for r in planes])) for k in planes[0] if k!='z'})
    row.update(split=ds,n=len(planes),spacing=spacing,provenance=provenance,seconds=time.time()-start)
    print(row)
    f=dest/'partial.json'
    f.write_text(json.dumps(row,allow_nan=False,default=lambda a:a.item()))
    f.replace(dest/'done.json')
execute()
