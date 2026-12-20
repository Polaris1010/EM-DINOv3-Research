from real_fusion import *
def load_enc(model,out):
    import wave_train_v1 as wave
    wave.ROOT=out
    _,build,_,info=wave.configure('P0','cellpose')
    net,_=build('cellpose')
    name=os.environ['BC_ARM']
    folder=Path('w2_b')/name/'formal/checkpoints/step000030000'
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
    out.mkdir()
    torch.cuda.set_per_process_memory_fraction(.78)
    arm=sys.argv[3]
    cnn=base()
    cnn.decoder.deep_supervision=False
    model=cnn
    if arm!='raw':
        run=Path(arm)
        meta=json.loads((run/'DONE.json').read_text())
        arm=meta['arm']
        assert meta['actual']==2000
        if arm!='N0':
            model=RealGeometry(cnn,load_enc(dict(N1='P0',N2='Clean-C0_100k',N3='Clean-C1_100k')[arm],out))
        state=torch.load(next(run.glob('results/**/checkpoint_final.pth')),map_location='cpu',weights_only=False)['network_weights']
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

    sup=full>.5
    lab=watershed(edge-full,ndi.label((full>.8)&(edge<.2))[0],mask=sup)
    paths=json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())
    gt=zarr.open_group(str(B.parent/'MitoVerse_data'/next(r['zarr'] for r in paths if r['volume_id']==key)),mode='r')['mito']
    assert lab.shape==gt.shape
    s=VolumeScore()
    for z in range(len(lab)):s.add(gt[z],lab[z],None)
    (out/'scores.json').write_text(json.dumps(metrics(s),default=float))
    from skimage.measure import label
    p,b=full,edge
    def drop(ids,k):
        sizes=np.bincount(ids.ravel())
        ids[sizes[ids]<k]=0
    del lab
    sup=p>.6
    seeds=label((p>.95)&(b<.5))
    drop(seeds,20)
    ids=watershed(-p.astype(np.float64),seeds,mask=sup)
    drop(ids,64)
    ids=label(ids,connectivity=1)
    s=VolumeScore()
    for z in range(len(ids)):s.add(gt[z],ids[z],None)
    (out/'D4.json').write_text(json.dumps(metrics(s),default=float))
    (out/'READY').write_text(str(time.time()-t))
if __name__=='__main__':
    torch.set_num_threads(2)
    main(sys.argv[1],Path(sys.argv[2]))
