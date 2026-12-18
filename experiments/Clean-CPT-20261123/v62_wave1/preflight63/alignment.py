import sys,json,os
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from fusion_check import *
def skips_geometry(encoder):
    origin=np.zeros(3)
    stride=np.ones(3,int)
    for stage in encoder.stages:
        for c in stage.modules():
            if isinstance(c,nn.Conv3d):
                origin+=stride*((np.array(c.kernel_size)-1)*c.dilation/2-c.padding)
                stride*=c.stride
        yield tuple(stride.tolist()),tuple(origin.tolist())
def centers(encoder,features):
    for i,(stride,origin) in enumerate(skips_geometry(encoder)):
        if i in (2,3):
            yield torch.stack(torch.meshgrid(*[torch.arange(k,device=features[i].device,dtype=torch.float32)*s+a for k,s,a in zip(features[i].shape[2:],stride,origin)],indexing='ij'),-1)
@torch.no_grad()
def check():
    sys.path.append(str(B/'frontier_baselines_20261202/envs/nnunet/lib/python3.11/site-packages'))
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    cm=PlansManager(str(pre/'nnUNetPlans.json')).get_configuration('3d_fullres')
    net=base().eval()
    enc=net.encoder
    print(cm.patch_size,cm.pool_op_kernel_sizes,enc.strides,enc.stages)
    x=torch.zeros((2,1,*patch),device='cuda')
    feats=enc(x)
    info=dict(input=list(x.shape),plan=cm.pool_op_kernel_sizes,strides=np.asarray(enc.strides).tolist(),stages=[])
    assert np.array_equal(cm.pool_op_kernel_sizes,enc.strides)
    coords=list(centers(enc,feats))
    f=Fusion([128,256],dim=3,width=3).cuda()
    for m in f.reduce:m.weight.copy_(torch.eye(3));m.bias.zero_()
    for m in f.out:
        m.weight.zero_();m.bias.zero_()
        m.weight[:3,:3,0,0,0].copy_(torch.eye(3))
    f.gates.fill_(1)
    for i,(s,o) in enumerate(skips_geometry(enc)):
        sh=list(feats[i].shape)
        row=dict(stage=i,shape=sh,stride=s,origin=o,maximum=[(k-1)*a+b for k,a,b in zip(sh[2:],s,o)])
        info['stages'].append(row)
        if i not in [2,3]:continue
        c=coords[i-2]
        old=torch.stack(torch.meshgrid(*[torch.arange(k,device='cuda',dtype=torch.float32)*2**i for k in sh[2:]],indexing='ij'),-1)
        row.update(old_max=old[-1,-1,-1].tolist(),equal=torch.equal(old,c),outside=int(((c<0)|(c>=c.new_tensor(patch))).any(-1).sum()))
        assert row['equal']
        row['extended']=int(((c<c.new_tensor([0,7.5,7.5]))|(c>c.new_tensor([79,151.5,183.5]))).any(-1).sum())
        row['fraction']=row['extended']/c[...,0].numel()
    for name,sign,offset,scale in [('native',[1]*3,[0]*3,1),('flip_crop',[-1,1,-1],[150,33,301],1),('window',[1]*3,[12,78,96],1),('zoom',[1]*3,[5]*3,1.25)]:
        axes=[torch.arange(n,device='cuda').float() for n in patch]
        xyz=torch.stack(torch.meshgrid(*axes,indexing='ij'),0)
        xyz=xyz*xyz.new_tensor(sign)[:,None,None,None]*scale+xyz.new_tensor(offset)[:,None,None,None]
        tok=F.avg_pool3d(xyz[None],(1,16,16)).permute(0,2,3,4,1).reshape(1,80,-1,3)
        out=f([tok]*4,[torch.zeros_like(a[:1]) for a in feats[2:4]],(10,12),coords)
        for i,(y,c) in enumerate(zip(out,coords)):
            expected=torch.minimum(torch.maximum(c,c.new_tensor([0,7.5,7.5])),c.new_tensor([79,151.5,183.5]))*c.new_tensor(sign)*scale+c.new_tensor(offset)
            err=float((y[0,:3].movedim(0,-1)-expected).abs().max())
            info['stages'][i+2][name]=err
            assert err<0.001
    print(json.dumps(info))
if __name__=='__main__':check()
