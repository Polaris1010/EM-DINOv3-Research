"""Local interface checks only. No trained encoder or nnU-Net weights loaded."""
import math, sys, runpy
import torch
from torch import nn
import torch.nn.functional as F

def phase(rope,h,w,physical=None,ref=None):
    if physical is None:
        return rope(H=h,W=w)
    if rope.training: raise ValueError("frozen evaluation only")
    if physical.shape!=(h,w,2) or not torch.isfinite(physical).all():raise ValueError('invalid coordinates')
    if ref is None or min(ref)<=0:raise ValueError('missing training FOV')
    p=physical.to(rope.periods)
    c=2*(p-p.mean((0,1)))/p.new_tensor(ref)
    a=(2*math.pi*c.reshape(-1,2,1)/rope.periods).flatten(1).repeat(1,2)
    return a.sin(),a.cos()

def intervene(tokens,n,mode,other=None,seed=0):
    # input B,N,D in a pre-block hook, first token CLS
    assert n>0 and tokens.shape[1]>n+1
    t=tokens.clone()
    u=t[:,1:n+1]
    if mode=='zero':u.zero_()
    elif mode=='swap':
        assert tokens.size(0)>1
        u.copy_(u.roll(1,0))
    elif mode=='paired':
        assert other.shape==tokens.shape
        u.copy_(other[:,1:n+1])
    elif mode=='random':
        g=torch.Generator(device=t.device).manual_seed(seed)
        v=torch.randn(u.shape,generator=g,device=t.device,dtype=t.dtype)
        u.copy_((v-v.mean(-1,True))/v.std(-1,keepdim=True)*u.std(-1,keepdim=True)+u.mean(-1,True))
    else:raise ValueError(mode)
    return t

class Fusion(nn.Module):
    """XY tokens supplied as four B,Z,N,D tensors. CNN coordinates in input voxels."""
    def __init__(self,channels,dim=1024,width=16):
        super().__init__()
        self.reduce=nn.ModuleList(nn.Linear(dim,width) for _ in range(4))
        self.out=nn.ModuleList(nn.Conv3d(4*width,c,1) for c in channels)
        self.gates=nn.Parameter(torch.zeros(len(channels)))
    def forward(self,tokens,skips,hw,centers):
        h,w=hw
        assert len(tokens)==4 and len(skips)==len(self.out)==len(centers)==2
        features=torch.cat([p(x.detach()) for p,x in zip(self.reduce,tokens)],-1)
        b,z,n,d=features.shape
        assert h*w==n
        features=features.reshape(b,z,h,w,d).permute(0,4,1,2,3)
        results=[]
        for i,(x,c) in enumerate(zip(skips,centers)):
            assert c.shape==(*x.shape[2:],3)
            grid=2*(c+.5)/c.new_tensor([z,16*h,16*w])-1
            v=F.grid_sample(features,grid.flip(-1).expand(b,-1,-1,-1,-1),mode='bilinear',padding_mode='border',align_corners=False)
            r=self.gates[i]*self.out[i](v)
            factor=r.new_ones((r.shape[0],1,1,1,1))
            if i==0:
                if self.r8half:factor=factor*.5
                elif self.r8cap:
                    axes=(1,2,3,4)
                    power=x.detach().float().square().mean(axes,keepdim=True).clamp_min(1e-16)
                    energy=r.float().square().mean(axes,keepdim=True)
                    budget=power*self.r8cap**2
                    factor=(budget/energy.maximum(budget)).sqrt()
            eff=r*factor.to(r.dtype)
            if self.r8record:
                with torch.no_grad():
                    def values(t):
                        v=t.float()
                        return [v.norm(dim=1).mean((1,2,3)),v.square().mean((1,2,3,4)).sqrt()]
                    if i==0:self.r8stats=[]
                    self.r8stats.append(torch.stack([*values(x),*values(r),*values(eff),factor.flatten()],1))
            results.append(x+eff)
        return results

if __name__=='__main__':
    torch.manual_seed(15)
    torch.set_num_threads(2)
    m=runpy.run_path(sys.argv[1])['RopePositionEmbedding'](1024,num_heads=16,dtype=torch.float32).eval()
    for n in [8,12,16,20,24]:
        xy=torch.stack(torch.meshgrid(*[torch.arange(n)+.5]*2,indexing='ij'),-1)*16*8
        for a,b,c in zip(m(H=n,W=n),phase(m,n,n),phase(m,n,n,xy,[n*16*8]*2)):
            assert torch.equal(a,b)
            torch.testing.assert_close(b,c,atol=1e-6,rtol=1e-6)
    x=torch.randn(2,21,1024)
    for mode in ('zero','swap','paired','random'):
        y=intervene(x,4,mode,x.flip(0))
        assert torch.equal(y[:,0],x[:,0]) and torch.equal(y[:,5:],x[:,5:])
        if mode=='random':
            for fn in (torch.mean,torch.std):torch.testing.assert_close(fn(x,-1),fn(y,-1))
    f=Fusion([32,64])
    t=[torch.randn(1,4,16,1024,requires_grad=True) for _ in range(4)]
    xs=[torch.randn(1,32,4,8,8),torch.randn(1,64,2,4,4)]
    grids=[torch.stack(torch.meshgrid(*[(torch.arange(k)+.5)*s/k-.5 for k,s in zip(v.shape[2:],(4,64,64))],indexing='ij'),-1) for v in xs]
    for step in [0,1]:
        f.zero_grad()
        res=f(t,xs,(4,4),grids)
        if not step: assert all(torch.equal(a,b) for a,b in zip(res,xs))
        sum(v.square().mean() for v in res).backward()
        assert all(a.grad is None for a in t) and (f.gates.grad.abs()>0).all()
        if step:assert all(p.weight.grad.norm()>0 for p in f.reduce)
        with torch.no_grad():f.gates.sub_(f.gates.grad)
    print('PASS',torch.__version__,'CPU: official RoPE identity 5 grids, 4 register controls, zero gate identity and gradients after update')
