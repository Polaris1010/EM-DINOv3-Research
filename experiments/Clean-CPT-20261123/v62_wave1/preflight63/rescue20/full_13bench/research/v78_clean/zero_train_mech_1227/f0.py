from core import *
import gpu
m=sys.argv[1];gpu.claim(list(M).index(m));gpu.init()
import torch
net=gpu.model(m)
assert read(U/'protocol.json')['weights'][m]['sha']==sha(ck(m))
rows=[];norm={}
def hook(mod,ins,out):
 for l,(x,y) in enumerate(zip(ins[1],out)):
  r=y-x
  a,b=x.norm(dim=1),r.norm(dim=1);v=b/a.clamp_min(1e-7)
  rows.append(dict(case=k,frac=f,sha=h,layer=l+2,rho=(b.mean()/a.mean()).item(),point=v.mean().item(),median=v.median().item(),p95=v.quantile(.95).item(),small=int((a<1e-7).sum()),gate=mod.gates[l].item(),r=b.mean().item(),x=a.mean().item()))
 return [x+1.*(y-x) for x,y in zip(ins[1],out)]
def nh(i):
 def capture(mod,ins,out):norm[i]=dict(norm_in=ins[0].float().square().mean().sqrt().item(),norm_out=out.float().square().mean().sqrt().item())
 return capture
for i,s in enumerate(net.cnn.decoder.stages):
 n=next(x for x in s.modules() if isinstance(x,torch.nn.InstanceNorm3d))
 n.register_forward_hook(nh(len(net.cnn.decoder.stages)-1-i))
ref=[x for x in csv.DictReader((D/'feature.csv').open()) if x['model']=='1' and x['layer']=='2']
assert len(ref)==33
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 for row in ref:
  k=row['case'];f=float(row['patch']);a=gpu.patch(k,f);h=hashlib.sha256(a.tobytes()).hexdigest();assert h==row['sha']
  x=torch.from_numpy(a)[None,None].cuda()
  y=net(x)
  hd=net.fusion.register_forward_hook(hook)
  t=net(x);hd.remove()
  assert torch.isfinite(t).all()
  for rec in rows[-2:]:rec.update(norm[rec['layer']],diff=(t-y).abs().max().item())
  assert torch.equal(t,y)
rho=mean([q['rho'] for q in rows[::2]])
assert abs(rho-{'P':2.827,'16':4.29464,'15':50.57722,'10':77.9418}[m])<.001
table(U/'fusion'/('patch'+m+'.csv'),rows)
dump(U/'status'/('rho'+m+'.json'),dict(rho=rho,maxdiff=max(r['diff'] for r in rows),peak=torch.cuda.max_memory_reserved()/2**30))
print(m,rho)
