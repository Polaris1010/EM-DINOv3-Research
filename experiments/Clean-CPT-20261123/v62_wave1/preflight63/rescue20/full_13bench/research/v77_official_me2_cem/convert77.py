import sys,os,json,tifffile,numpy as np
from pathlib import Path
from scipy.ndimage import minimum_filter
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parent/'v76/ME2_official_dev_23_11'))
import revised_sources as src
assert src.fold==json.loads((X/'DATA_MANIFEST.json').read_text())['fold']
for split in ['val','train']:
 for k in src.fold[split]:
  d=X/'tifs'/split/k
  if (d/'ready').exists():continue
  for a in ['images','masks','valid']:(d/a).mkdir(exist_ok=True,parents=True)
  raw,gt,*v=[np.asanyarray(z.dataobj).transpose(2,1,0) for z in src.check(k)]
  ok=v[0]>0 if v else None
  if ok is not None and 'pyra' in k:ok=minimum_filter(ok,9,mode='nearest')
  assert raw.dtype==np.uint8,raw.dtype
  for i,(a,b) in enumerate(zip(raw,gt)):
   fn=f'slice_{i:04}.tif'
   if ok is not None:
    a=np.where(ok[i],a,0);b=np.where(ok[i],b,0)
    tifffile.imwrite(d/'valid'/fn,ok[i].astype('u1'))
   assert b.max()<65536 and b.min()>=0
   tifffile.imwrite(d/'images'/fn,a)
   tifffile.imwrite(d/'masks'/fn,b.astype('u2'))
  print(split,k,len(raw));(d/'ready').touch()
(X/'TIFS_READY').touch()
