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
rng=np.random.default_rng(20261015)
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
    return x,torch.from_numpy(y),g+'/'+n
def batch(i,b):
    assert tuple(b['data'].shape)==(2,1,80,160,192)
    data,y,keys=zip(*(draw(j) for j in (i*2,i*2+1)))
    data=torch.stack(data)[:,None,None].expand(-1,-1,80,-1,-1).contiguous()
    targets=[]
    for t in b['target']:
        v=torch.zeros_like(t)
        v[:,:,v.shape[2]//2]=F.interpolate(torch.stack(y).float()[:,None],v.shape[-2:],mode='nearest-exact').to(t.dtype)
        targets.append(v)
    return dict(data=data,target=targets,keys=keys)
if __name__=='__main__':
    import torch.nn as nn
    torch.set_num_threads(2)
    print(src,len(items),len(groups),'seed=20261015, 5000 draws without replacement')
    (R/'cem_order.json').write_text(json.dumps([items[i] for i in order]))
    hits=count=0
    for i in range(128):
        a,y=draw(i,True)
        touch=np.zeros(a.shape,bool)
        for axis in (0,1):
            x,z=np.swapaxes(a,0,axis),np.swapaxes(touch,0,axis)
            diff=(x[1:]>0)&(x[:-1]>0)&(x[1:]!=x[:-1])
            z[1:]|=diff;z[:-1]|=diff
        assert np.all((y[touch]&8192)>0) and not (y[touch]&4095).any()
        hits+=int(touch.sum());count+=int(touch.any())
    assert hits>0
    print('128 real train images, contact images',count,'pixels',hits,'C coverage=1, D errors=0')
    s=(R/'train.py').read_text()
    exec(s[s.index('def unpack'):s.index('class Matched')])
    p=json.loads(next((R/'prepared').glob('*/nnUNetPlans.json')).read_text())['configurations']['3d_fullres']
    strides=p['architecture']['arch_kwargs']['strides']
    sizes=np.array([80,160,192])//np.cumprod(strides,axis=0)[:-1]
    b=batch(0,dict(data=torch.empty(2,1,80,160,192),target=[torch.empty(2,1,*s,dtype=torch.int16) for s in sizes]))
    outs=[torch.zeros(2,3,*s,requires_grad=True) for s in sizes]
    loss=IndependentBCD()(outs,b['target']);loss.backward()
    for v in outs[:-1]:
        z=v.shape[2]//2
        assert not v.grad[:,:,:z].any() and not v.grad[:,:,z+1:].any()
        assert (v.grad[:,:,z].abs().sum((0,2,3))>0).all()
    print('Ignore noncenter gradient max=0; center BCD gradient nonzero',sizes.tolist(),float(loss.detach()))
    (R/'LABELS_READY').touch(exist_ok=False)
    print('PASS')
