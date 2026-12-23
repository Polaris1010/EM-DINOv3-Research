import sys,os
sys.path.insert(0,os.getcwd())
from real_fusion import *
A=Path(__file__).parent;R=Path('rescue20/bcd10k').resolve()
import zarr
sys.path.append(str(B/'frontier_baselines_20261202/envs/nnunet/lib/python3.11/site-packages'))
sp=cfg['spacing']
train=json.loads((pre/'splits_final.json').read_text())[0]['train']
assert len(train)==12 and not {'muller21_high_c1','jiang25_vol2'}.intersection(train)
meta={r['volume_id']:r for r in json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())}
def get(k,rng):
 assert k in train
 props=pickle.load(open(dataset/(k+'.pkl'),'rb'))
 g=zarr.open_group(str(B.parent/'MitoVerse_data'/meta[k]['zarr']),mode='r')
 x=np.load(dataset/(k+'.npy'),mmap_mode='r')[0]
 labels=np.load(R/'prepared'/pre.name/dataset.name/(k+'_seg.npy'),mmap_mode='r')[0]
 size=np.minimum(x.shape,[144,288,352]);patch=tuple(map(int,size));
 if min(size-[80,160,192])<0:return
 for rep in range(30):
  starts=rng.integers(np.array(x.shape)-patch+1)
  sl=tuple(slice(i,i+n) for i,n in zip(starts,patch))
  lab=np.array(labels[sl],dtype=np.int32)
  if (lab<16384).any() or np.sum((lab&4096)>0)<128:continue
  iz,iy,ix=[a+np.minimum(b-a-1,((np.arange(i,i+j)+.5)*(b-a)/n).astype(int)) for (a,b),n,i,j in zip(props['bbox_used_for_cropping'],x.shape,starts,patch)]
  sub=g['mito'][iz[0]:iz[-1]+1,iy[0]:iy[-1]+1,ix[0]:ix[-1]+1]
  gt=sub[np.ix_(iz-iz[0],iy-iy[0],ix-ix[0])]
  assert np.array_equal(gt>0,(lab&4096)>0)
  yield np.array(x[sl]),gt,lab,starts

