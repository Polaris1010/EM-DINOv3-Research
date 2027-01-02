from pre import *
import tifffile as tif,numpy as np
C=PF.parents[3];m=C/'mb1_official_benchmark_20261015'
l=read(m/'MB1_benchmark_manifest.json')['entries']
rows=[]
for a in l:
 if a['dataset']!='TEM-100':continue
 f,g=map(Path,[a['image_path'],a['label_path']]);k=a['image_id']
 assert f.stem==g.stem==k and sha(f)==a['image_file_sha256'] and sha(g)==a['gt_file_sha256']
 im=tif.imread(f);gt=tif.imread(g)
 assert im.shape==gt.shape==tuple(a['shape_zyx'][1:]) and im.ndim==2
 ids=np.unique(gt)
 rows.append(dict(image_id=k,image=f,label=g,image_sha=sha(f),gt_sha=sha(g),shape=im.shape,axes='YX',dtype=im.dtype,gt_dtype=gt.dtype,ids=int((ids>0).sum()),max=int(gt.max()),min=int(gt.min()),spacing=a['spacing_yx_nm'],spacing_source=a['spacing_status'],mask='all native',gt='instance IDs',nonconstant=int(np.ptp(im)>0)))
assert len(rows)==len({r['image_id'] for r in rows})==100
write(X/'tem/manifest_100.csv',rows)
print('TEM100',len(set(r['image_sha'] for r in rows)),min(r['min'] for r in rows),min(r['ids'] for r in rows),sum(r['ids'] for r in rows),set(str(r['dtype']) for r in rows))
write(X/'tem/infer.csv',({q:r[q] for q in ('image_id','image','image_sha','shape')} for r in rows))
from scipy import ndimage as nd
from skimage.segmentation import watershed
import cc3d
q=np.zeros((40,40),bool);q[:4,:5]=1;q[4:8,5:10]=1;q[-1,:19]=1
a,n=nd.label(q,np.ones((3,3)))
assert n==2 and (cc3d.connected_components(a,connectivity=4)).max()==3
a[np.bincount(a.ravel())[a]<20]=0
assert np.count_nonzero(a)==40 and not a[-1].any()
h=np.zeros((10,16),bool);h[2:6,1:6]=1;h[2:6,9:14]=1
g=h.copy();g[3,6:9]=1
z,n=nd.label(g,np.ones((3,3)));z[~h]=0
assert n==1 and np.array_equal(z>0,h) and np.unique(watershed(-g.astype(float),z,mask=g)).size==2
assert nd.label(np.zeros_like(g))[1]==0
write(X/'tem/adapter_checks.csv',[dict(test=i,state='PASS') for i in ['diag8','final4','19/20','two_peaks','fresh_marker']])
