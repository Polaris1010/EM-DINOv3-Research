from fix8 import *
from plan import stamp,mem,timewait
import infer as prev
import shutil,traceback
i=int(sys.argv[1])
assert 0<=i<4 and (host()=='99' or i<3) and 'EM_STAGE2_RMS_CAP' not in os.environ
owner=jobs[i+(4 if host()=='97' else 0)]
jobs=['HM-15','PH-15','PHM-15','H-16','HM-16','PH-16','PHM-16']
def project(m,t):return Y/'validation'/(m+'_'+str(t)+'.json')
def each():
 for step in [200,2000,6000,10000]:
  for m in sorted(jobs,key=lambda a:a!=owner):
   if not (path(m)/f'step{step}.READY').is_file():continue
   if not project(m,step).exists():yield m,step,'patch'
   if step==10000 and read(path(m)/'paired10000.json')==read(E/'training'/('H-15' if m.endswith('15') else 'C4-16')/'paired10000.json') and (path(m)/'DONE.json').is_file():
    for k in V:
     if not (rel(m,k)/'ready').exists():yield m,step,k
def done():
 return all((rel(m,k)/'ready').is_file() for k in V for m in jobs)
def pause():
 if mem()<115 or shutil.disk_usage(Y).free<2**40:return True
 return sum((rel(m,k)/'ready').is_file() and not scorefile(m,k).exists() for m in jobs for k in V)>=21
def worker():
 device=False
 loaded=None;net=None
 while not done():
  for m,step,k in each():
   key8=f'v_{m}_{step}_{k}'
   if (Y/'locks'/key8).exists():continue
   if pause():break
   if not device:
    gpu=claim(i);gpu.U=Y;device=True
    import torch
   if not reserve(key8):continue
   try:
    if (m,step)!=loaded:
     if net is not None:del net;torch.cuda.empty_cache()
     mod=meta(m);apply(m,True)
     cc=read(path(m)/'config.json')
     assert cc['source']==sha(Y/'source/patched/interfaces.py')
     verify(m,cc['config'])
     w=path(m)/f'iteration_{step}.pth'
     whash=sha(w)
     dest=Y/'cache'/f'encoder_{os.getpid()}';dest.mkdir(exist_ok=True)
     cnn=gpu.rf.base();cnn.decoder.deep_supervision=False
     net=gpu.rf.RealGeometry(cnn,gpu.rf.load_enc(mod['encoder'],dest))
     sd=torch.load(w,weights_only=False,map_location='cpu',mmap=True)
     net.load_state_dict(sd['network_weights'],strict=True)
     del sd
     net.requires_grad_(False).eval()
     verify(m,read(path(m)/f'config{step}.json'))
     loaded=m,step
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
     if k=='patch':
      samples=[]
      for s in V:
       for frac in [.25,.5,.75]:
        p=gpu.patch(s,frac);y=net(torch.from_numpy(p)[None,None].cuda())
        assert torch.isfinite(y).all()
        samples.append(dict(case=s,frac=frac,sha=stamp(p),stats=torch.stack(net.fusion.r8stats).cpu().tolist()))
      dump(project(m,step),dict(hash=whash,samples=samples))
     else:
      sig=digest([whash,meta(m),k,sha(Path(__file__)),sha(U/'infer.py'),cc['source'],sha(Y/'protocol.json')])
      scope=dict(vars(prev),torch=torch,mult=lambda *_:1,root=lambda *a:rel(m,k),fingerprint=lambda *a:sig)
      src=inspect.getsource(prev.run).replace('hd=None if alt else net.fusion.register_forward_hook(hook)','hd=None')
      exec(src,scope)
      with torch.autocast('cuda',enabled=False):scope['run'](net,m,k,'unit')
    print('OK',m,k,step,time.ctime(),flush=True)
   except Exception:
    dump(Y/'status'/(key8+'.fail'),dict(reason=traceback.format_exc()));raise
   break
  else:
   return
   timewait(45)
   continue
  if pause():timewait(60)
if __name__=='__main__':worker()
