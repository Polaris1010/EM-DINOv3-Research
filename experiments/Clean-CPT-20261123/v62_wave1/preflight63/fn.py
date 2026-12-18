from real_fusion import *
from scipy.ndimage import map_coordinates
import zarr
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.75)
out=Path(sys.argv[1]);out.mkdir()
vit=load_enc('Clean-C1_100k',out)
cnn=base()
net=RealGeometry(cnn,vit)
net.load_state_dict(torch.load(next((D/'v62_N3_a').glob('results/**/checkpoint_final.pth')),weights_only=False,map_location='cpu')['network_weights'],strict=True)
net.eval()
paths=json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())
@torch.inference_mode()
def sample(key):
    vol=np.load(dataset/(key+'.npy'),mmap_mode='r')[0]
    props=pickle.load((dataset/(key+'.pkl')).open('rb'))
    g=zarr.open_group(str(B.parent/'MitoVerse_data'/next(r['zarr'] for r in paths if r['volume_id']==key)),mode='r')
    offset=np.array(props['bbox_used_for_cropping'])[:,0]
    ratio=np.array(props['shape_after_cropping_and_before_resampling'])/vol.shape
    origin=(np.array(vol.shape)-patch)//2
    raw=g['img'][:]
    gt=g['mito'][:]
    idx=np.indices(patch,dtype=np.float64)
    for i in range(3):idx[i]=(idx[i]+origin[i]+.5)*ratio[i]-.5+offset[i]
    y=map_coordinates(gt,idx,order=0,mode='nearest')
    # Instance identity by dominant patch label.
    blocks=y.reshape(80,10,16,12,16).transpose(0,1,3,2,4).reshape(-1,256)
    ids=np.asarray([np.bincount(v.astype(int)).argmax() for v in blocks])
    x=torch.tensor(vol[tuple(slice(a,a+n) for a,n in zip(origin,patch))],device='cuda')[None,None].float()
    raw=torch.tensor(map_coordinates(raw,idx,order=3,mode='nearest',output=np.float32),device='cuda').clamp(0,255)/255
    rgb=(raw[:,None]-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.autocast('cuda',dtype=torch.float16):skips=cnn.encoder(x)
    for mode,img in [('FN0',x[0,0][:,None].expand(-1,3,-1,-1)),('FN1',rgb)]:
        layers=[[],[],[],[]]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for chunk in img.split(8):
                for buf,feat in zip(layers,vit.get_intermediate_layers(chunk,n=[5,11,17,23],return_class_token=True,return_extra_tokens=True)):
                    buf.append(feat)
        tok=[torch.cat([v[0] for v in ls]).float()[None] for ls in layers]
        mixed=net.fusion(tok,[s.float() for s in skips[2:4]],(10,12),list(centers(cnn.encoder,skips)))
        rms=[float((a-b).square().mean().sqrt()/b.float().square().mean().sqrt()) for a,b in zip(mixed,skips[2:4])]
        ind=np.flatnonzero(ids)
        for i,t in enumerate(tok):
            reg=torch.cat([v[-1] for v in layers[i]]).float()
            assert reg.shape==(80,4,1024),reg.shape
            flat=t.flatten(0,2)
            sub=flat[::12];sub=sub-sub.mean(0)
            v=torch.linalg.eigvalsh(sub@sub.T).clamp_min(0).sqrt()
            p=v/v.sum()
            norm=F.normalize(flat)
            def cos(a,b):return float((norm[a]*norm[b]).sum(1).mean()) if len(a) else None
            rng=np.random.default_rng(15)
            a=rng.choice(ind,20000)
            b=rng.choice(ind,20000)
            same=(ids[a]==ids[b])&(a!=b)
            diff=ids[a]!=ids[b]
            print(json.dumps(dict(volume=key,mode=mode,layer=[5,11,17,23][i],origin=origin.tolist(),mean=float(img.mean()),var=float(img.var()),quantiles=torch.quantile(img,img.new_tensor([0,.01,.5,.99,1])).tolist(),patch=float(flat.norm(dim=-1).mean()),register=float(reg.norm(dim=-1).mean()),erank=float((-(p*p.clamp_min(1e-10).log()).sum()).exp()),nfg=len(ind),same=cos(a[same],b[same]),different=cos(a[diff],b[diff]),fg_bg=cos(a,rng.choice(np.flatnonzero(ids==0),len(a))),residual=rms)),flush=True)
for k in ['jiang25_vol2','muller21_high_c1']:sample(k)
