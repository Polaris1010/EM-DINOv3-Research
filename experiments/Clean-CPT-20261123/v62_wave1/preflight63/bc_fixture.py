import numpy as np,sys,json
from pathlib import Path
from scipy import ndimage as ndi
from skimage.segmentation import watershed
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prepare_bc import target
for name in ('touching','spaced','thin','speck','no_seed'):
    ids=np.zeros((5,64,64),np.int32)
    ids[1:4,10:40,5:25]=1
    if name in ['touching','spaced']:
        start=25 if name=='touching' else 33
        ids[1:4,10:40,start:50]=2
    if name=='thin':
        ids[:]=0;ids[2,22,2:61]=1
    semantic=target(ids,np.ones_like(ids,bool))
    assert np.array_equal(semantic==1,ids>0)
    id_edge=np.zeros_like(ids,bool)
    for axis in [0,1,2]:
        a=np.swapaxes(ids,0,axis);e=np.swapaxes(id_edge,0,axis)
        diff=(a[1:]!=a[:-1])&(a[1:]>0)&(a[:-1]>0)
        e[1:]|=diff;e[:-1]|=diff
    assert id_edge.any()==(name=='touching')
    p=(ids>0)*(.7 if name=='no_seed' else .99)
    if name=='speck':p[0,60,60]=1
    seeds,n=ndi.label(p>.8)
    lab=watershed((semantic==2)-p,seeds,mask=p>.5)
    assert n==dict(touching=1,spaced=2,thin=1,speck=2,no_seed=0)[name]
    print(json.dumps(dict(name=name,gt=int(ids.max()),class2=int((semantic==2).sum()),id_edge=int(id_edge.sum()),D0_markers=n,post_fg=int((lab>0).sum()))))
