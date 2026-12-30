from pathlib import Path
import numpy as np, json, torch, tifffile, hashlib, os
from scipy import ndimage as nd
import torch.nn.functional as F
R=Path(__file__).resolve().parent
base=Path.cwd().parents[3]
src=base.parent/'MitoNet/dataset/EMPIAR-11037/cem_mitolab'
m=json.loads((base/'cem_mitolab_three_20261118/manifest.json').read_text())
groups=sorted(set(m['groups'])-set(m['validation']))
items=[(g,row[0]) for g in groups for row in m['groups'][g]]
assert len(items)==20447 and len(set(items))==len(items)
rng=np.random.default_rng(20261017)
order=rng.permutation(len(items))[:5000]
def target(x):
    _,inv=np.unique(x,return_inverse=True)
    ids=inv.reshape(x.shape).astype('i4')+int(x.min()>0)
    hi=nd.maximum_filter(ids,footprint=nd.generate_binary_structure(2,1))
    lo=nd.minimum_filter(ids,footprint=nd.generate_binary_structure(2,1))
    lowpos=nd.minimum_filter(np.where(ids>0,ids,2**30),footprint=nd.generate_binary_structure(2,1))
    c=hi!=lo
    touch=(ids>0)&(hi!=lowpos)
    y=(16384+4096*(ids>0)+8192*c).astype('i2')
    for k,bb in enumerate(nd.find_objects(ids),1):
        if bb is None:continue
        mask=ids[bb]==k
        d=nd.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
        d[touch[bb]]=0
        y[bb][mask]+=np.rint(4095*d[mask]/max(1,d.max())).astype('i2')
        if d.max():assert (y[bb][mask]&4095).max()==4095
    return y
def draw(i,test=False):
    g,n=items[order[i]]
    f=src/g
    a,ids=[tifffile.imread(f/k/n) for k in ('images','masks')]
    assert a.ndim==2 and a.shape==ids.shape and ids.min()>=0 and ids.dtype.kind in 'iu'
    x=torch.from_numpy(a.astype('f4'))[None,None]
    x=F.interpolate(x,(160,192),mode='bilinear',align_corners=False)[0,0]
    x=(x-x.mean())/x.std(unbiased=False).clamp_min(1e-6)
    ids=F.interpolate(torch.from_numpy(ids.astype('f4'))[None,None],(160,192),mode='nearest-exact')[0,0].numpy().astype('i4')
    y=target(ids)
    if test:return ids,y
    assert ids.max()<32768
    _ids.append(torch.from_numpy(ids.astype('i2')))
    return x,torch.from_numpy(y),g+'/'+n
_ids=[]
def batch(i,b):
    _ids.clear()
    assert tuple(b['data'].shape)==(2,1,80,160,192)
    data,y,keys=zip(*(draw(j) for j in (i*2,i*2+1)))
    data=torch.stack(data)[:,None,None].expand(-1,-1,80,-1,-1).contiguous()
    targets=[]
    for t in b['target']:
        v=torch.zeros_like(t)
        v[:,:,v.shape[2]//2]=F.interpolate(torch.stack(y).float()[:,None],v.shape[-2:],mode='nearest-exact').to(t.dtype)
        targets.append(v)
    return dict(data=data,target=targets,keys=keys)
