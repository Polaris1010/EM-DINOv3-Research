import sys,os
sys.path.insert(0,os.getcwd())
from real_fusion import *
import zarr,csv
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.linear_model import LogisticRegression
from scipy import ndimage as ndi
A=Path(__file__).parent
out=A/'probe'
out.mkdir(exist_ok=True)
split=json.loads((pre/'splits_final.json').read_text())[0]
assert len(split['train'])==12 and split['val']==['jiang25_vol2','muller21_high_c1']
meta={r['volume_id']:r for r in json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())}
layers=[5,11,17,23]
def sample(k):
 r=meta[k]
 g=zarr.open_group(str(B.parent/'MitoVerse_data'/r['zarr']),mode='r')
 sp=r['spacing_zyx_nm']
 assert sp and list(g.attrs['mitoverse']['voxel_nm'])[::-1]==sp
 z,h,w=g['mito'].shape
 n=min(256,h,w)//16*16
 rng=np.random.default_rng(20261015)
 for i in np.linspace(0,z-2,min(z-1,96 if k in split['val'] else 32),dtype=int):
  ids=g['mito'][i:i+2]
  ok=(g['mask'][i:i+2]>0) if 'mask' in g else np.ones_like(ids,bool)
  ok&=ids>=0
  both=(ids>0).all(0)&ok.all(0)
  contact=both&(ids[0]!=ids[1])
  xy=(ids[0]!=np.roll(ids[0],1,1))&(ids[0]>0)&(np.roll(ids[0],1,1)>0)
  pool=np.argwhere(contact if contact.any() else xy if xy.any() else both)
  if not len(pool):continue
  y,x=np.clip(pool[rng.integers(len(pool))]-n//2,0,[h-n,w-n])
  sl=np.s_[i:i+2,y:y+n,x:x+n]
  img=g['img'][sl].astype('f')
  yield i,img,ids[:,y:y+n,x:x+n],ok[:,y:y+n,x:x+n],sp
def metric(y,x):
 return [roc_auc_score(y,x),average_precision_score(y,x)] if len(set(y))==2 else [None,None]

