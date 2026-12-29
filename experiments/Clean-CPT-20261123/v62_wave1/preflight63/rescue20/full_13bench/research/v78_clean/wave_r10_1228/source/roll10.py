from fix8 import *
import guard10
from plan import stamp,mem,timewait
import infer as prev
import traceback,shutil
def run(m):
 assert m in jobs and read(path(m)/'DONE.json')['actual']==10000
 assert read(path(m)/'encoder_initial.json')==read(path(m)/'encoder_final.json')
 for i in [200,2000,6000,10000]:
  anchor=Path(os.environ['b'])/'training'/('H-16' if m.endswith('16') else 'PH-15')
  assert read(path(m)/f'paired{i}.json')==read(anchor/f'paired{i}.json')
 gpu=guard10.device(m);gpu.U=Y
 import torch
 apply(m,True)
 spec=meta(m)
 cc=read(path(m)/'config.json')
 assert cc['source']==sha(Y/'source/patched/interfaces.py')
 dest=Y/'cache'/('encoder_'+m);dest.mkdir()
 cnn=gpu.rf.base();cnn.decoder.deep_supervision=False
 net=gpu.rf.RealGeometry(cnn,gpu.rf.load_enc(spec['encoder'],dest))
 for step in [200,2000,6000,10000]:
  verify(m,read(path(m)/f'config{step}.json'))
  wt=path(m)/f'iteration_{step}.pth'
  whash=sha(wt)
  sd=torch.load(wt,weights_only=False,map_location='cpu',mmap=True)
  net.load_state_dict(sd['network_weights'],strict=True)
  del sd
  net.requires_grad_(False).eval()
  samples=[]
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
   for k in V:
    for frac in [.25,.5,.75]:
     p=gpu.patch(k,frac)
     y=net(torch.from_numpy(p)[None,None].cuda())
     assert torch.isfinite(y).all()
     samples.append(dict(case=k,frac=frac,sha=stamp(p),stats=torch.stack(net.fusion.r8stats).cpu().tolist()))
  dump(Y/'validation'/f'{m}_{step}.json',dict(hash=whash,samples=samples))
 assert step==10000 and net.fusion.r8half and not net.fusion.r8cap
 for k in V:
  assert reserve('infer_'+m+'_'+k)
  while mem()<100 or shutil.disk_usage(Y).free<2**40:timewait(60)
  guard10.state(m,'VALIDATE',case=k,uuid=gpu.uid)
  sig=digest([whash,spec,k,sha(Path(__file__)),sha(U/'infer.py'),cc['source'],sha(Y/'protocol.json')])
  scope=dict(vars(prev),torch=torch,mult=lambda *_:1,root=lambda *a:rel(m,k),fingerprint=lambda *a:sig)
  src=inspect.getsource(prev.run).replace('hd=None if alt else net.fusion.register_forward_hook(hook)','hd=None')
  assert 'register_forward_hook' not in src
  exec(src,scope)
  with torch.inference_mode():scope['run'](net,m,k,'unit')
  assert read(rel(m,k)/'ready')['key']==sig
 guard10.state(m,'FORWARD_DONE',keys=11)
if __name__=='__main__':run(sys.argv[1])

