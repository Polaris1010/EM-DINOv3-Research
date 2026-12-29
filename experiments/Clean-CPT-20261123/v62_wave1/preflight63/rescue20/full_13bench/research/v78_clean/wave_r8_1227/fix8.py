from base8 import *
import inspect,difflib
def apply(m,training):
 import torch,interfaces,real_fusion
 require(m)
 src=Y/'source/original/interfaces.py'
 assert sha(src)==sha(Path(interfaces.__file__)) and real_fusion.Integrated.__init__.__globals__['Fusion'] is interfaces.Fusion
 orig=src.read_text()
 text=orig.replace('results.append(x+self.gates[i]*self.out[i](v))','''r=self.gates[i]*self.out[i](v)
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
            results.append(x+eff)''')
 assert text!=orig
 p=Y/'source/patched/interfaces.py'
 if not p.exists():
  p.write_text(text)
  (Y/'source/source_diff.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),text.splitlines(True))))
 assert p.read_text()==text
 scope=dict(vars(interfaces))
 exec(compile(text,str(p),'exec'),scope)
 cls=interfaces.Fusion
 old=cls.forward
 cls.forward=scope['Fusion'].forward
 cls.r8half=m.startswith('H');cls.r8cap=cap(m);cls.r8record=training
 assert inspect.getsourcefile(cls.forward)==str(p)
 print('Fusion',p,sha(p),meta(m),flush=True)
 return old
