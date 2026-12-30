from xdata import *
from fix8 import apply
import traceback
import guard10
m=sys.argv[1];assert m in jobs
i=int(os.environ['CARD11'])
cfg=read(ext/'manifest.json')
assert keys==cfg['keys'] and cfg['models']==jobs
gpu9=guard10.device(m)
gpu9.U=ext
import torch
import real_fusion
sys.path.insert(0,str(Path.cwd()/'rescue20/bcd10k'))
from border_gate import mask2
code=Path('rescue20/bcd10k/predict.py').read_text()
scope={}
exec(code.split('name,key=sys.argv')[0],scope)
fun=code[code.index('def starts('):code.index('start=time.time()\nprobs=')]
fun=fun[:fun.index('    arm=str')]+"""    t=time.time();model=frozen
    im,props=prepare()
"""+fun[fun.index('    orig=im.shape'):]
scope.update(time=time)
exec(fun,scope)

assert torch.cuda.device_count()==1 and torch.cuda.get_device_properties(0).name.endswith('4090')
seq=[m];order=keys
def state(stage,m=None,k=None):
 dump(ext/'status'/('gpu_'+host()+str(i)+'.json'),dict(stage=stage,pid=os.getpid(),model=m,case=k,time=time.time(),uuid=gpu9.uid))
state('INIT')
loaded=None
for m in seq:
 for k in order:
  dest=work(m,k)
  if (dest/'READY').exists() or (ext/'locks'/('infer_'+m+k)).exists():continue
  while mem()<130 or shutil.disk_usage(ext).free<2**40:time.sleep(30)
  if not reserve('infer_'+m+k):continue
  try:
   state('FORWARD',m,k)
   if m!=loaded:
    if loaded:del scope['frozen'],net;torch.cuda.empty_cache()
    apply(m,False)
    w=path(m)/'iteration_10000.pth'
    fingerprint=sha(w)
    assert fingerprint==cfg['weights'][m]==good(m)
    cn=gpu9.rf.base();cn.decoder.deep_supervision=False
    tmp=ext/'cache'/('loader_'+host()+'_'+str(os.getpid())+'_'+m);tmp.mkdir()
    net=gpu9.rf.RealGeometry(cn,gpu9.rf.load_enc(meta(m)['encoder'],tmp))
    net.load_state_dict(torch.load(w,map_location='cpu',mmap=True,weights_only=False)['network_weights'],strict=True)
    net.requires_grad_(False).eval()
    assert net.fusion.r8half and not net.fusion.r8cap
    scope['frozen']=net;loaded=m
   dest.mkdir(exist_ok=True);assert not (dest/"READY").exists()
   torch.cuda.reset_peak_memory_stats()
   scope['prepare']=lambda:prep(k)
   start=time.time()
   with torch.inference_mode():arr=scope['main'](k,dest)
   raw=mbdata.load78(k,True) if k in mbdata.M else ts.load24(k,'image')
   assert raw.shape==arr[0].shape
   for x,y in zip(raw,arr[0]):y[mask2(x)]=0
   for n,t in enumerate(arr):
    assert np.isfinite(t).all()
    np.save(dest/f'{n}.npy',t)
   dump(dest/'READY',dict(model=m,case=k,checkpoint=fingerprint,sec=time.time()-start,peak=torch.cuda.max_memory_reserved()/2**30,source=sha(Path(__file__)),protocol=sha(ext/'manifest.json'),bcd=[stamp(a) for a in arr],gpu=gpu9.uid))
   del arr,raw,t
   print('READY',m,k,time.ctime())

  except Exception:
   dump(ext/'status'/('fail_infer_'+m+k),dict(reason=traceback.format_exc()))
   state('FAILED',m,k)
   raise
state('DONE')
