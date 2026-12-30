from fix8 import *
from loss10 import *
from importlib.metadata import version
import torch.nn as nn
torch.manual_seed(973)
assert not os.getenv('CUDA_VISIBLE_DEVICES')
torch.set_num_threads(2)
from torch.autograd import grad
for v0,fg in [(0,0),(1,0),(1,1)]:
 ids=torch.full((2,2,3,4),fg,dtype=torch.int16)
 ok=torch.full_like(ids,v0,dtype=torch.float)
 y=torch.zeros((2,3,2,3,4));y[:,0]=fg
 p=torch.rand_like(y,requires_grad=True)
 for cem in (False,True):
  a,_=calc(p,y,ok,ids,cem,0,False,False,False)
  b=distance(p,y,ok,'L1')
  assert torch.equal(a,b) and torch.equal(grad(a,p)[0],grad(b,p)[0])
  a,m=calc(p,y,ok,ids,cem,0,True,True)
  assert torch.isfinite(a) and torch.isfinite(grad(a,p)[0]).all()
  if not v0:assert a==0
print('R9 base gradient/edge cases PASS')
ids=torch.tensor([[[[1,0,2]],[[2,0,2]]],[[[4,3,0]],[[0,0,0]]]])
v=torch.ones_like(ids,dtype=torch.bool)
assert touch(ids,v,False).sum()==4 and touch(ids,v,True).sum()==2
v[1,0,0,1]=False
assert touch(ids,v,True).sum()==0
ids=torch.ones(2,1,1,100,dtype=torch.int16)
t=torch.ones_like(ids,dtype=torch.float);t[0,:,:,1:]=0
d=torch.full_like(t,.3,requires_grad=True)
p,n,s=corepen(d,t,ids,t>=0)
g=grad(p,d)[0].abs().flatten(1).sum(1)
assert n==2 and torch.allclose(g,torch.tensor([.25,.25])) and abs(float(p)-.0625)<1e-7
print('Peak 1:100, same ID different batch',g)
ids=torch.tensor([[[[1,2,2,0,0,0,0]]]])
ok=torch.ones_like(ids).float()
y=torch.zeros(1,3,1,1,7);y[:,0]=ids>0;y[:,2,0,0,2]=1
b=torch.tensor([.9,.9,.9,.30,.31,.29,.30],requires_grad=True)
d=torch.tensor([.09,.20,.2,.15,.12,.16,.09],requires_grad=True)
p=torch.stack([b,b*0,d]).reshape(y.shape)
def ev(z,c=True,f=True):
 a,m=calc(p,y,ok,ids,c,0,True,z,f)
 return grad(a,(b,d),retain_graph=True),m
h,m=ev(False);z,q=ev(True)
assert h[0].abs().sum()==0 and z[1][2]==0 and h[1][2]<0 and torch.equal(h[1][:2],z[1][:2]) and torch.equal(h[1][3:],z[1][3:])
assert m[5]==2 and m[7]==2 and m[4]==0
x=h[1]-ev(False,True,False)[0][1]
assert x[0]==x[3]==x[6]==0 and x[1]>0 and x[4]>0 and x[5]>0
assert torch.equal(ev(True,False)[0][1],ev(False,False)[0][1])
print('ZIB, HN',m.tolist(),q.tolist())
sys.path.insert(0,os.getcwd())
import real_fusion,interfaces
old=apply('IB-17',True)
f=interfaces.Fusion([128,256])
with torch.no_grad(): f.gates.fill_(1)
args=[ [torch.randn(2,4,4,1024) for j in range(4)], [torch.randn(2,c,2,4,4,requires_grad=True) for c in [128,256]],(2,2),[torch.zeros(2,4,4,3) for i in range(2)] ]
r=old(f,*args)
out=f(*args)
assert torch.equal(out[1],r[1]) and not torch.equal(r[0],args[1][0])
torch.testing.assert_close(out[0],(args[1][0]+r[0])*.5)
assert sha(Y/'source/patched/interfaces.py')==sha(Path(os.environ['b'])/'source/patched/interfaces.py')
for jid in jobs:
 spec=meta(jid)
 text=(Y/'source/patched'/(jid+'.py')).read_text()
 assert 'seed='+str(spec['seed']) in text and (spec['encoder']=='P0')==jid.startswith('P')
 exec(text[text.index('def unpack'):text.index('class Matched')])
 margin=calc;touch10=touch
 for iscem in [True,False]:
  L=IndependentBCD()
  mask8=spec["mask"] and iscem;L.zero8=[]
  L.ids10=ids;L.domain10='cem' if iscem else 'me2';L.metrics10=[]
  raw=torch.randn_like(y,requires_grad=True)
  tar=((ids>0)*4096+16384+(y[:,2]*4095).long())[:,None]
  rng=torch.get_rng_state()
  value=L([raw]*3,[tar]*3)
  raw0=raw.detach().clone().requires_grad_();orig=IndependentBCD()([raw0]*3,[tar]*3)
  g=grad(value,raw)[0];gg=grad(orig,raw0)[0]
  assert torch.equal(g[:,:2],gg[:,:2]) and torch.isfinite(g).all() and torch.equal(torch.get_rng_state(),rng)

  if mask8:assert L.zero8 and not any(L.zero8) and not g[:,2].any()
  if not spec["hn"] and not mask8:assert torch.equal(g,gg)
  if spec['zib'] and iscem:assert g[:,2,0,0,2]==0
 print(jid,spec,'PASS')
dump(Y/'audit'/('unit'+host()+'.json'),dict(sha=sha(Y/'source/patched/interfaces.py'),tests=sha(Path(__file__)),jobs=jobs,deps={n:version(n) for n in ['torch','numpy','scipy','scikit-image']},host=host(),status='PASS'))

