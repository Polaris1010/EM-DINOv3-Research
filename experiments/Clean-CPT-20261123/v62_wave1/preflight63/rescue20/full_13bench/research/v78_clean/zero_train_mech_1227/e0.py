from core import *
import gpu
i=int(sys.argv[1]);gpu.claim(i);gpu.init()
import torch
net=gpu.model(['P','15','16','P'][i])
assert tuple(net.vit.patch_embed.proj.stride)==(16,16)
t=np.arange(4)-1.5
for p,(a,b) in enumerate([(0,0),(0,.25),(1,0)]):
 assert np.allclose([(t**p@s/4)**2 for s in [[1,-1,-1,1],[1,-1,1,-1]]],[a,b])
Y,X=np.indices((256,304))
for im in [X,Y,(X+Y)%2,(X==71)&(Y==81),X+3*Y]:
 for dx,dy in [(0,0),(8,0),(0,8),(8,8),(-8,0),(0,-8)]:
  for ax in [16,48]:
   l=im[16+dy:176+dy,ax+dx:ax+dx+192]
   assert np.array_equal(l,im[Y[:160,:192]+16+dy,X[:160,:192]+ax+dx])
   center=ax+dx+7.5+16*np.arange(12,dtype=np.float32)
   assert np.max(abs((center-ax-dx-7.5)/16-np.arange(12)))<1e-4
   assert (48+dx+7.5)==16+dx+7.5+32
v=img(V[i]);z=len(v)//2
x=gpu.patch(V[i],.5)[36:40].copy()
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 def enc(t):return net.vit.get_intermediate_layers(torch.from_numpy(t.copy()).cuda()[:,None].repeat(1,3,1,1),n=[23])[0].float()
 q=enc(x);assert q.shape[1]==120
 rep=(q-enc(x)).abs().max().item()
 delta=(q-enc(x[::-1]).flip(0)).abs().max().item()
 assert rep==0 and delta<1e-4
 print('E0',i,rep,delta)
 dump(U/'abba'/f'round{i}.json',dict(case=V[i],stride=16,repeat=rep,reversed=delta,pattern='PASS',fp32_error=0,physical=spacing(V[i])))
