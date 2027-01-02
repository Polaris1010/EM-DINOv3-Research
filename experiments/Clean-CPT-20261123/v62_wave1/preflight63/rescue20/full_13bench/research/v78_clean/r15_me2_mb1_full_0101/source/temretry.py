from dispatch import *
import numpy as np
C=PF.parents[3]; old=C/'mb1_official_benchmark_20261015'
sc=old/'code';tem=X/'tem'
def init(m,d):
 if m in models:
  import forward
  rf,t=forward.setup()
  net=forward.model(m,d,rf,t)
  from scipy import ndimage as ndi
  txt=(forward.p/'border_gate.py').read_text()
  g=dict(np=np,ndi=ndi)
  exec(txt[txt.index('def mask2('):txt.index('def evaluate(')],g)
  mask2=g['mask2']
  src=(forward.p/'predict.py').read_text()
  scope=dict(np=np)
  exec(src[src.index('def starts('):src.index('@torch.inference_mode()')],scope)
  P=rf.patch;assert P==(80,160,192)
  W=np.ones(P,np.float32)
  for ax,n in enumerate(P):
   shape=[1]*3;shape[ax]=n
   W*=np.exp(-.5*((np.arange(n)-(n-1)/2)/(n/8))**2).reshape(shape)
  w=W[40].copy()
  def do(x):
   im=x.astype('f');mu=im.mean();sd=im.std();im-=mu;im/=max(sd,1e-8)
   pad=[(max(0,q-k)//2,max(0,q-k)-max(0,q-k)//2) for k,q in zip(x.shape,P[1:])]
   im=np.pad(im,pad);a=np.zeros((3,*im.shape),'f');b=np.zeros(im.shape,'f')
   c=list(itertools.product(*[scope['starts'](n,q) for n,q in zip(im.shape,P[1:])]))
   for h in range(0,len(c),2):
    ss=[tuple(slice(i,i+q) for i,q in zip(r,P[1:])) for r in c[h:h+2]]
    inp=np.stack([np.broadcast_to(im[s],P) for s in ss])
    with t.autocast('cuda',dtype=t.bfloat16):v=net(t.from_numpy(inp).cuda()[:,None])
    for sl,val in zip(ss,v[:,:,40].float().cpu().numpy()):
     a[(slice(None),*sl)]+=val*w;b[sl]+=w
   assert b.min()>0
   l,r=[i for i,j in pad];arr=t.from_numpy(a/b).sigmoid().numpy()[:,l:l+x.shape[0],r:r+x.shape[1]].copy()
   arr[0][mask2(x)]=0
   return arr
  return do
 if m.startswith('uSAM2'):
  import apg
  run,get,_,ref=apg.api()
  opts=dict(model_type=ref['weight'],ndim=2,device='cuda')
  mode=m.split('-')[1].lower()
  pred,obj=get(**opts,segmentation_mode=mode)
  def one(x):
   if hasattr(obj,'clear_state'):obj.clear_state()
   if hasattr(pred,'reset_predictor'):pred.reset_predictor()
   a=run(pred,obj,x,**opts)
   if hasattr(obj,'clear_state'):obj.clear_state()
   return a
  return one
 assert m=='MitoNet-FT'
 sys.path.extend([str(C.parent/'envs/meddinov3/lib/python3.11/site-packages')])
 sys.path.insert(0,str(sc))
 import infer
 return infer.mitonet(dict(checkpoint_path=str(B.parent/'v77_official_me2_cem/ft_best.pt')))
def process(m,part=0,n=1):
 d=X/'pred'/('tem_'+m);d.mkdir(exist_ok=True)
 if m!='MitoNet-ZS':
  import torch,tifffile as tif
  loader=d/('loader_'+str(os.getpid()));loader.mkdir()
  fn=init(m,loader)
 for r in tab(tem/'infer.csv')[part::n]:
  k=r['image_id'];q=d/(k+'.json')
  if q.exists():continue
  img=Path(r['image']);assert sha(img)==r['image_sha']
  target=d/(k+'.npy')
  start=time.time()
  if m=='MitoNet-ZS':
   o=old/'runs/O'/('TEM_'+k)
   a=read(Path(str(o)+'_inference.json'))
   assert a['protocol_sha256']==sha(old/'MB1_protocol.json') and a['manifest_sha256']==sha(old/'MB1_benchmark_manifest.json')
   assert a['checkpoint_sha256']=='487d63dd1deb971a3e374785b350673ee5427e0ffcd44880bf9a54f6c2c4bf04' and a['panoptic_retained'] and not a['gt_read_by_inference']
   z=np.load(str(o)+'_panoptic.npy',mmap_mode='r')[0]
  else:
   x=tif.imread(img)
   torch.cuda.reset_peak_memory_stats()
   with torch.inference_mode():z=fn(x)
   assert np.isfinite(z).all()
  assert str(z.shape[-2:])==r['shape']
  if m not in models:assert z.ndim==2 and z.dtype.kind in 'ui' and z.min()>=0
  with target.with_suffix('.part').open('wb') as f:np.save(f,z)
  target.with_suffix('.part').rename(target)
  save(q,dict(m=m,k=k,hash=sha(target),image=r['image_sha'],source=sha(__file__),protocol=sha(tem/'protocol_2d.yaml'),time=time.time()-start,peak=None if m=='MitoNet-ZS' else torch.cuda.max_memory_reserved()/2**30))
  print(m,k,round(time.time()-start,2))
if __name__=='__main__':
 i,m=sys.argv[1:3]
 assert m in models+native
 if i!='cpu':acquire(i)
 assert not (X/'locks'/('tem_'+m)).exists() or (X/'locks'/('tem_'+m)/'FAILED').exists()
 execute('tem2_'+m,36,lambda:process(m))
