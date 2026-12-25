import sys,os
from pathlib import Path
sys.path.insert(0,os.getcwd())
from real_fusion import *
import io
A=Path(__file__).parent
old=Path('rescue20/bcd10k').resolve()
class Select(RealGeometry):
 def __init__(self,cnn,vit,mode):
  super().__init__(cnn,vit)
  self.isolate=mode=='C8'
 def forward(self,x):
  y=super().forward(x)
  if not self.isolate:return y
  z=self.cnn(x)
  def join(a,b):return torch.cat((a[:,:2],b[:,2:]),1)
  if torch.is_tensor(y):return join(y,z)
  return [join(a,b) for a,b in zip(y,z)]
def weighted(p,y,ok,level):
 # Exact zero D among valid foreground contour voxels encodes contact or degenerate contact-only GT.
 contact=((y[:,0]>.5)&(y[:,1]>.5)&(y[:,2]==0)&(ok>0)).float()
 band=contact.clone()
 for ax,h in enumerate(cfg['spacing']):
  if h*1e6*(2**level)<=20:
   for sign in [-1,1]:
    a=[slice(None)]*4;b=a.copy()
    a[ax+1]=slice(1,None);b[ax+1]=slice(None,-1)
    if sign<0:a,b=b,a
    band[tuple(a)]=torch.maximum(band[tuple(a)],contact[tuple(b)])
 wt=ok*(1+5*band)
 return (wt*F.smooth_l1_loss(p[:,2],y[:,2],reduction='none')).sum()/wt.sum().clamp_min(1)
if __name__=='__main__':
 mode=sys.argv[2].split('_')[0]
 assert mode in ['C7','C8','C9']
 s=(old/'train.py').read_text()
 s=s[:s.index('assert {')]+s[s.index('assert (pre/'):]
 s=s.replace("R=Path(__file__).resolve().parent","R=old").replace("out=R/run","out=A/run").replace('RealGeometry(self.network,vit)','Select(self.network,vit,mode)')
 if mode=='C7':
  s=s.replace('for w,raw,t in zip(weights,outs,targets):','for level,(w,raw,t) in enumerate(zip(weights,outs,targets)):').replace("dist=(ok*F.smooth_l1_loss(p[:,2],y[:,2],reduction='none')).sum()/den","dist=weighted(p,y,ok,level)")
  assert 'dist=weighted' in s
 if mode=='C9':
  from critical_v2 import penalty,test
  test()
  s=s.replace('        return components.sum()',"""        extra=components.sum()*0
        if outs[0].shape[-1]>2 and trainer.network.training:
            ok,y=unpack(targets[0])
            extra=penalty(outs[0].float().sigmoid(),y,ok)
        self.topo=float(extra.detach())
        return components.sum()+.1*extra""")
 s=s.replace('        res=super().train_step(batch)',"""        reference=json.loads(next(baselog))
        assert reference['data_sha']==h and sample['target']==reference['target'] and sample['source']==reference['source'] and lr==reference['lr']
        res=super().train_step(batch)
        sample['topo']=getattr(self.loss,'topo',None)
        if self.n in (200,2000):
            assert self.versions==[p._version for p in vit.parameters()]
            assert any(z['proj_grad']>0 for z in log)
            if mode=='C9':assert any(z['topo']>0 for z in log)
            print('paired PASS',self.n,flush=True)""")
 s=s.replace('in (2000,6000','in (200,2000,6000').replace('            (out/f\'step','''            if self.n==200:
                chk=torch.load(out/'iteration_200.pth',map_location='cpu',weights_only=False)
                assert chk['optimizer_state']['state']
                assert all(torch.equal(x.cpu(),chk['network_weights'][k]) for k,x in self.network.state_dict().items())
                if mode=='C8':
                    self.network.eval()
                    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                        x=torch.zeros((1,1,*patch),device='cuda')
                        y1=self.network(x)[0]
                        def perturb(module,args,res):return [a+torch.randn_like(a) for a in res]
                        with torch.random.fork_rng():
                            hk=self.network.fusion.register_forward_hook(perturb)
                            y2=self.network(x)[0];hk.remove()
                        assert torch.equal(y1[:,2],y2[:,2]) and not torch.equal(y1[:,:2],y2[:,:2])
                    self.network.train()
            (out/f'step''')
 baselog=(old/'FG1_BCD_10k/trace.jsonl').open()
 exec(compile(s,'r2paired','exec'))

