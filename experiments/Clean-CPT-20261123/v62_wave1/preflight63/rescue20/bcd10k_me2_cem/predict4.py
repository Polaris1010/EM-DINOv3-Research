"""Read-only input caches. All outputs local to this trial."""
import os,sys
sys.path.insert(0,os.getcwd())
from real_fusion import *
sys.path.insert(0,str(Path.cwd()/'rescue20/bcd10k_me2_cem'))
from decode4 import R,models,val,score,dump,read
from scipy import ndimage as ndi
import math,itertools,zarr
sys.path.insert(0,str(W))
front=B/'frontier_baselines_20261202'
sys.path.append(str(front/'envs/nnunet/lib/python3.11/site-packages'))
torch.set_num_threads(2)
name,key=sys.argv[1:]
trial=name.replace('_6k','_10k')
step=6000 if name.endswith('_6k') else 10000
assert trial in models
run=R/trial
internal=key in val
if not internal:
    lock=read(R/'bcd_internal_lock.json')
    assert lock['volumes']==list(val) and lock['models']==list(models)
dest=R/('internal' if internal else 'external')/name/key
dest.mkdir(parents=True,exist_ok=True)
if not internal and (dest/'done.json').exists():sys.exit(0)
if internal and (dest/'READY').exists():sys.exit(0)
def prepare():
    if internal:return np.load(dataset/(key+'.npy'),mmap_mode='r')[0],pickle.load((dataset/(key+'.pkl')).open('rb'))
    cache=Path('rescue20/external22')/('input_'+key)
    assert (cache/'ready').is_file()
    if key!='me2-pyra_test01':return np.load(cache/'x.npy',mmap_mode='r'),read(cache/'props.json')
    path=cache/'x.npy'
    with path.open('rb') as h:
        assert h.read(8)==b'\x93NUMPY\x01\x00'
        offset=10+int.from_bytes(h.read(2),'little')
        header=h.read(offset-10).decode('ascii').strip()
        assert header=="{'descr': '<f4', 'fortran_order': False, 'shape': (np.int64(938), np.int64(2849), np.int64(2849)), }",header
    assert offset==128 and path.stat().st_size==offset+938*2849*2849*4
    print('read-only cache layout verified')
    return np.memmap(path,mode='r',dtype='<f4',shape=(938,2849,2849),offset=offset),json.loads((cache/'props.json').read_text())

def starts(n,p):
    assert n>=p
    return np.rint(np.linspace(0,n-p,1+int(np.ceil((n-p)/(p*.5))))).astype(int)
@torch.inference_mode()
def main(key,out):
    out.mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(.78)
    arm=str(R/trial)
    cnn=base()
    cnn.decoder.deep_supervision=False
    model=cnn
    if arm!='raw':
        run=Path(arm)
        meta=read(run/'DONE.json')
        arm=meta['arm']
        assert meta['actual']==10000
        if arm!='N0':
            model=RealGeometry(cnn,load_enc(dict(N1='P0',N2='Clean-C0_100k',N3='Clean-C1_100k')[arm],out))
        state=torch.load(run/f'iteration_{step}.pth',map_location='cpu',weights_only=False)['network_weights']
        model.load_state_dict(state,strict=True)
        del state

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


        with torch.autocast('cuda',dtype=torch.bfloat16): y=model(x)
        assert y.shape==(len(x),3,*patch)
        for sl,val in zip(slices,y.float().cpu().numpy()):
            sums[(slice(None),*sl)]+=val*weight
            count[sl]+=weight
        if i%100==0:print(i,time.time()-t,torch.cuda.max_memory_reserved()/2**30)
    assert count.min()>0
    sums/=count
    del count
    assert all(np.isfinite(sl).all() for channel in sums for sl in channel)
    sums=sums[(slice(None),)+tuple(slice(a,a+n) for (a,b),n in zip(pads,orig))]
    shape=tuple(props['shape_before_cropping'])
    crop=tuple(props['shape_after_cropping_and_before_resampling'])
    offsets=[a for a,b in props['bbox_used_for_cropping']]
    assert all(b-a==n for (a,b),n in zip(props['bbox_used_for_cropping'],crop))
    # Linear interpolation of logits with voxel-center alignment in Z slabs.
    full=np.zeros(shape,np.float32)
    edge=np.zeros(shape,np.float32)
    dist=np.zeros(shape,np.float32)
    ratio=np.array(orig)/np.array(crop)
    for z in range(0,crop[0],8):
        size=(min(8,crop[0]-z),*crop[1:])
        offset=(ratio-1)*.5+[ratio[0]*z,0,0]
        logits=np.stack([ndi.affine_transform(x,np.diag(ratio),offset,output_shape=size,order=1,mode='nearest') for x in sums])
        q=torch.from_numpy(logits).sigmoid().numpy()
        sl=tuple(slice(a,a+n) for a,n in zip(np.array(offsets)+[z,0,0],size))
        full[sl],edge[sl],dist[sl]=q
    del sums


    return full,edge,dist

start=time.time()
probs=main(key,dest)
cost=dict(inference_seconds=time.time()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
if internal:
    for c,pr in zip('bcd',probs):np.save(dest/(c+'.npy'),pr)
    dump(dest/'cost.json',cost)
    (dest/'READY').touch()
    sys.exit(0)
sys.path.insert(0,str(front))
import bench_inputs as bi
manifest=json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())
pyra=key=='me2-pyra_test01'
if pyra:
    here=Path.cwd()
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

assert all(pr.shape==shape for pr in probs)
row=score(probs,lock['thresholds'],name,key,spacing,truth,valid)
row.update(dataset=ds,seconds=time.time()-start,**cost)
dump(dest/'done.json',row)
print(row)
