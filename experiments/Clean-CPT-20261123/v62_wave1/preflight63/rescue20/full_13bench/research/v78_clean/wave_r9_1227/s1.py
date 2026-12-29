from fix8 import *
m='HM-15'
gpu=claim(3);gpu.U=Y
import torch,interfaces
old=apply(m,True)
net=gpu.model('16')
f=net.fusion
device='cuda'
torch.manual_seed(20261015)
tokens=[torch.randn(2,4,4,1024,device=device) for _ in range(4)]
xs=[torch.randn(2,c,2,4,4,device=device,requires_grad=True) for c in [128,256]]
coords=[torch.zeros(2,4,4,3,device=device) for _ in xs]
args=tokens,xs,(2,2),coords
ref=old(f,*args)

assert sha(Y/'source/patched/interfaces.py')==sha(E/'source/patched/interfaces.py')
assert f.r8half and not f.r8cap and 'EM_STAGE2_RMS_CAP' not in os.environ
y=f(*args)
assert torch.equal(ref[1],y[1]) and (ref[0]!=xs[0]).any()
torch.testing.assert_close(y[0],(xs[0]+ref[0])*.5,atol=2e-5,rtol=1e-5)
assert torch.equal(f.r8stats[0][:,5],f.r8stats[0][:,3]*.5)
print('actual half PASS')
with torch.no_grad():
 f.gates.fill_(1)
 for layer in f.out:layer.weight.zero_();layer.bias.zero_()
y=f(*args)
assert all(torch.equal(u,v) for u,v in zip(y,xs))
vers=[p._version for p in net.vit.parameters()]
net.cnn.requires_grad_(True);f.requires_grad_(True)
inp=torch.randn(1,1,32,64,64,device=device)
with torch.autocast('cuda',dtype=torch.bfloat16):z=net(inp)
assert torch.isfinite(z).all()
z.float().square().mean().backward()
assert all(torch.isfinite(l.weight.grad).all() and l.weight.grad.norm()>0 for l in f.out)
assert not net.vit.training and all(p.grad is None and not p.requires_grad for p in net.vit.parameters()) and vers==[p._version for p in net.vit.parameters()]
p=Y/'audit/s1_ck.pt'
torch.save(dict(config=meta(m),state=f.state_dict()),p)
a=torch.load(p,weights_only=True);verify(m,a['config'])
try:verify('H-15',a['config'])
except AssertionError:pass
else:raise ValueError()
f.load_state_dict(a['state'],strict=True)
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):assert torch.equal(net(inp),z)
dump(Y/'status/s1_ok',dict(grads=[float(t.weight.grad.norm()) for t in f.out],sha=sha(Y/'source/patched/interfaces.py'),test=sha(Path(__file__))))
print('PASS')
