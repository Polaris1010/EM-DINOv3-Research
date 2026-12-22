from real_fusion import *
original_loader=load_enc
import sys,math
from collections import Counter
name,key,step=sys.argv[1:]
step=int(step)
root=Path('rescue20')
dest=root/'full10k_three_tracks'/'internal'/(name+'_'+str(step)+'_'+key)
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
        state=torch.load(run/f'iteration_{step}.pth',map_location='cpu',weights_only=False)['network_weights']
        from aux27 import Aff
        model=Aff(model)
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
    sums=np.zeros((10,*im.shape),np.float32)
    count=np.zeros(im.shape,np.float32)
    coords=list(itertools.product(*[starts(n,p) for n,p in zip(im.shape,patch)]))
    print('volume',key,im.shape,len(coords))
    for i in range(0,len(coords),2):
        slices=[tuple(slice(a,a+p) for a,p in zip(v,patch)) for v in coords[i:i+2]]
        x=torch.from_numpy(np.stack([im[sl] for sl in slices])).cuda()[:,None]
        if sys.argv[4]=='inv':x=-x
        if sys.argv[4]=='low':x=x*.75
        with torch.autocast('cuda',dtype=torch.bfloat16): y=model(x).float().sigmoid()
        assert y.shape==(len(x),10,*patch)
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
    import subprocess
    ratio=np.array(im.shape)/np.array(crop)
    (out/'cost.json').write_text(json.dumps(dict(seconds=time.time()-t,peak_GiB=torch.cuda.max_memory_reserved()/2**30)))
    f=out/'prob.npy'
    np.save(f,sums);del sums
    subprocess.run([str(B.parent/'envs/microsam/bin/python'),'-B','mwsdecode27.py',str(f),str(out/'mws.npy')],check=True)
    lab=np.load(out/'mws.npy',mmap_mode='r')
    ids=np.zeros(shape,np.uint32)
    sl=tuple(slice(a,a+n) for a,n in zip(offsets,crop))
    ids[sl]=ndi.affine_transform(lab,np.diag(ratio),(ratio-1)*.5,output_shape=crop,order=0,mode='nearest')
    import cal27
    cal27.name=name;cal27.key=key
    gt,v=cal27.truth(key)
    s=VolumeScore()
    for z in range(len(ids)):s.add(gt[z],ids[z],None)
    cal27.write(out/'metrics.csv',list(cal27.scan(s,np.bincount(ids.ravel()),v)))
    (out/'COMPLETE').touch()
name_global=name
dest.parent.mkdir(exist_ok=True)
torch.set_num_threads(2)
main(key,dest)
