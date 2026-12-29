from ext9 import *
from fix8 import apply
import traceback
i=int(sys.argv[1])
assert (ext/'manifest.json').exists()
first=(i==3 and host()=='97')
if first:assert all((Y/'validation'/f'{n}_6000.json').exists() for n in jobs)
gpu9=claim(i);gpu9.U=Y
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
owner='H-15' if first else jobs[i+(0 if host()=='99' else 4)]
order=sorted(keys,key=lambda k:np.prod(prep(k)[0].shape),reverse=True)
loaded=None
for m in sorted(arms,key=lambda m:m!=owner):
 if not good(m):continue
 for k in order:
  if k=='salivary_gland' and (i!=0 or mem()<210):continue
  if sum((work(u,v)/'READY').exists() and not scored(u,v).exists() for u in arms for v in keys)>=22:timewait(45);sys.exit()
  dest=work(m,k)
  if (dest/'READY').exists() or (Y/'locks'/(('retry_' if (ext/('fail_'+m+k)).exists() else 'ext_')+m+k)).exists():continue
  if mem()<110 or shutil.disk_usage(Y).free<2**40:sys.exit()
  if not reserve(('retry_' if (ext/('fail_'+m+k)).exists() else 'ext_')+m+k):continue
  try:
   if m!=loaded:
    if loaded:del scope['frozen'],net;torch.cuda.empty_cache()
    apply(m,False)
    p=folder9(m);w=p/'iteration_10000.pth'
    c=read(p/'config.json')
    assert c['config']==read(p/'config10000.json')==meta(m)
    assert c['source']==sha(Y/'source/patched/interfaces.py')
    fingerprint=sha(w)
    if m=='H-15':assert fingerprint==read(Y/'status/reuse')[0]['sha']
    cn=gpu9.rf.base();cn.decoder.deep_supervision=False
    tmp=ext/'cache'/('loader'+str(os.getpid()));tmp.mkdir(exist_ok=True)
    net=gpu9.rf.RealGeometry(cn,gpu9.rf.load_enc(meta(m)['encoder'],tmp))
    net.load_state_dict(torch.load(w,map_location='cpu',mmap=True,weights_only=False)['network_weights'],strict=True)
    net.requires_grad_(False).eval()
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
   dump(dest/'READY',dict(model=m,case=k,checkpoint=fingerprint,sec=time.time()-start,peak=torch.cuda.max_memory_reserved()/2**30,source=sha(Path(__file__)),gpu=gpu9.uid))
   del arr,raw,t
   print('READY',m,k,time.ctime())
  except Exception:
   dump(ext/('retryfail_'+m+k),dict(reason=traceback.format_exc()));raise
