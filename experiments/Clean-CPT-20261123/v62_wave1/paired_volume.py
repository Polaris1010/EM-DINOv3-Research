"""Native two-volume engineering check with N0 smoke weights, no TTA."""
from fusion_check import *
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
    assert key in json.loads((pre/'splits_final.json').read_text())[0]['val']
    torch.cuda.set_per_process_memory_fraction(.78)
    run=D/sys.argv[3]
    arm=json.loads((run/'DONE.json').read_text())['arm']
    cnn=base()
    cnn.decoder.deep_supervision=False
    model=cnn if arm=='N0' else Integrated(cnn,load_enc(dict(N1='P0',N2='Clean-C0_100k',N3='Clean-C1_100k')[arm],out))
    files=list(run.glob('results/**/checkpoint_final.pth'))
    assert len(files)==1
    state=torch.load(files[0],map_location='cpu',weights_only=False)['network_weights']
    model.load_state_dict(state,strict=True)
    del state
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
    support=full>.5
    markers,n=ndi.label((full>.8)&(edge<.2))
    print('seeds',n,'support',support.sum(),flush=True)
    labels=watershed(edge-full,markers,connectivity=1,mask=support)
    assert labels.shape==shape
    paths=json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())
    g=zarr.open_group(str(B.parent/'MitoVerse_data'/next(r['zarr'] for r in paths if r['volume_id']==key)),mode='r')
    assert g['mito'].shape==shape
    s=VolumeScore()
    tp_pre=tp_post=gt_px=pred_px=0
    for z in range(shape[0]):
        gt=g['mito'][z]
        valid=g['mask'][z]!=0 if 'mask' in g else np.ones(gt.shape,bool)
        pos=(gt>0)&valid
        gt_px+=int(pos.sum())
        tp_pre+=int((pos&support[z]).sum())
        tp_post+=int((pos&(labels[z]>0)).sum())
        pred_px+=int(((labels[z]>0)&valid).sum())
        s.add(gt,labels[z],valid)
    result=metrics(s)
    result.update(arm=arm,tp_pre=tp_pre,tp_post=tp_post,gt_px=gt_px,pred_px=pred_px)
    print('direct',arm,gt_px,pred_px,tp_pre,tp_post,flush=True)
    assert abs(result['Dice3D']-2*tp_post/max(1,gt_px+pred_px))<1e-6
    result.update(volume=key,windows=len(coords),markers=n,unseeded_voxels=int(support.sum()-np.count_nonzero(labels)),seconds=time.time()-t,peak_gib=torch.cuda.max_memory_reserved()/2**30)
    print(result)
    (out/'DONE.json').write_text(json.dumps(result,default=float))
if __name__=='__main__':torch.set_num_threads(3);main(sys.argv[1],D/sys.argv[2])
