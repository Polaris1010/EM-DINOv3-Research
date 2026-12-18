from alignment import *
from scipy.ndimage import affine_transform
import zarr
for k in ['muller21_high_c1','muller21_high_c3','jiang25_vol2']:
    row=next(r for r in json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text()) if r['volume_id']==k)
    g=zarr.open_group(str(B.parent/'MitoVerse_data'/row['zarr']),mode='r')
    props=pickle.load((dataset/(k+'.pkl')).open('rb'))
    seg=np.load(dataset/(k+'_seg.npy'),mmap_mode='r')[0]
    shape=tuple(props['shape_before_cropping'])
    crop=tuple(props['shape_after_cropping_and_before_resampling'])
    bbox=props['bbox_used_for_cropping']
    spacing=np.array(g.attrs['mitoverse']['voxel_nm'][::-1])
    assert g['mito'].shape==shape and np.allclose(spacing,1e6*np.array(props['spacing']),rtol=.001)
    assert json.loads((pre/'nnUNetPlans.json').read_text())['transpose_forward']==[0,1,2]
    ratio=np.array(seg.shape)/crop
    gt=g['mito'][:]>0
    pred=np.zeros_like(gt)
    sl=tuple(slice(i,j) for i,j in bbox)
    pred[sl]=affine_transform((seg==1).astype(np.float32),np.diag(ratio),(ratio-1)*.5,output_shape=crop,order=1,mode='nearest')>.5
    print(json.dumps(dict(volume=k,shape=shape,processed=seg.shape,bbox=bbox,spacing_nm=spacing.tolist(),origin=props['sitk_stuff']['origin'],direction=props['sitk_stuff']['direction'],GT_roundtrip=2*int((pred & gt).sum())/int(pred.sum()+gt.sum())),default=float),flush=True)
