from oracle import VolumeScore
def starts(n,p):
    assert n>=p
    return np.rint(np.linspace(0,n-p,1+int(np.ceil((n-p)/(p*.5))))).astype(int)
@torch.inference_mode()
def test3(key,scale,inv):

    if (scale,inv)==(1,0):
        d=root/'post21'/('FG1_CleanC0_100k_10k_at6k_'+key)
        return [np.load(d/(n+'.npy'),mmap_mode='r') for n in ('fg','edge')]
    t=time.time()
    im=np.load(dataset/(key+'.npy'),mmap_mode='r')[0]
    if scale!=1:im=ndi.zoom(im,(1,scale,scale),order=1)
    if inv:im=-im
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


    return full,edge
model=RealGeometry(base(),net.enc)
model.cnn.decoder.deep_supervision=False
path=next((root/'FG1_CleanC0_100k_10k').glob('results/**/checkpoint_best.pth'))
model.load_state_dict(torch.load(path,map_location='cpu',mmap=True,weights_only=False)['network_weights'])
model.eval()
for key in ['jiang25_vol2','muller21_high_c1']:
    gt,v=truth(key)
    a=zarr.open_group(str(B.parent/'MitoVerse_data'/next(x['zarr'] for x in paths if x['volume_id']==key)),mode='r')['img']
    result=[]
    for scale,inv in opts:
        prob,edge=test3(key,scale,inv)
        vals=[signals(255-a[z] if inv else a[z],prob[z]) for z in range(a.shape[0])]
        seeds=label((prob>.95)&(edge<.5))
        seeds[np.bincount(seeds.ravel())[seeds]<20]=0
        ids=watershed(-prob.astype('float64'),seeds,mask=prob>.6)
        ids[np.bincount(ids.ravel())[ids]<64]=0
        ids=label(ids,connectivity=1)
        sc=VolumeScore()
        for z in range(gt.shape[0]):sc.add(gt[z],ids[z],None)
        mm=sc.result()
        result.append(dict(scale=scale,inv=inv,entropy=np.mean(vals,axis=0)[0],cos=np.mean(vals,axis=0)[1],dice=mm['Dice3D'],pq=mm['PQ3D']))
        del seeds,ids,prob,edge
    write('FG1-6k',key,result);report()
(out/'TTA_DONE').touch()
