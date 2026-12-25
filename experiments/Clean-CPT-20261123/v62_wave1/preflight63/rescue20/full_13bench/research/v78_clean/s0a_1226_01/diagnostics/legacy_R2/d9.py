import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pick import pick
from widepatch import *
import itertools
torch.set_num_threads(2)
d=Path(__file__).parent/('stage'+sys.argv[1])
d.mkdir(exist_ok=True)
m=RealGeometry(base(),load_enc('Clean-C0_100k',d)).cuda().eval()
m.cnn.decoder.deep_supervision=False
cache={}
def hook(mod,args,result):
 cache['raw']=args[1];cache['coord']=args[3]
m.fusion.register_forward_hook(hook)
m.cnn.decoder.register_forward_pre_hook(lambda mod,args:cache.update(skip=list(args[0])))
for step in [10000]:
 state=torch.load(R/'FG1_BCD_10k'/f'iteration_{step}.pth',map_location='cpu',weights_only=False)['network_weights']
 m.load_state_dict(state,strict=True)
 del state
 for i,k in enumerate(train):
  rng=np.random.default_rng(20261223+i)
  for j,(raw,gt,lab,starts) in enumerate(itertools.islice(get(k,rng),3)):
   name=f'{k}-{j}-{step}'
   ref=np.load(A/'wide'/(name+'.npz'))
   assert np.array_equal(starts,ref['starts'])
   now=time.monotonic()
   cs=pick(ref['on'],3*i+j)
   print(name,list(cs),time.monotonic()-now,flush=True)
   if not cs:continue
   sub=[80,160,192]
   coords=list(itertools.product(*[[0,n-h] if n>h else [0] for n,h in zip(raw.shape,sub)]))
   buf=np.zeros((3*(1+len(cs)),*raw.shape),'f')
   cnt=np.zeros(raw.shape,'f')
   weight=1.
   for j0,n in enumerate(sub):
    sh=[1]*3;sh[j0]=n
    weight=weight*np.exp(-.5*((np.arange(n)-(n-1)/2)/(n/8))**2).reshape(sh)
   for loc in coords:
    sl=tuple(slice(l,l+n) for l,n in zip(loc,sub))
    x=torch.from_numpy(raw[sl])[None,None].cuda()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
     outs=[m(x)[0]]
     skips=cache['skip']
     for c in cs.values():
      z=list(skips)
      for h,grid in enumerate(cache['coord']):
       if h+2!=int(sys.argv[1]):continue
       mask=((grid-grid.new_tensor(np.subtract(c,loc))).abs()<=grid.new_tensor([5,12,12])).all(-1)
       z[h+2]=torch.where(mask,cache['raw'][h].to(z[h+2]),z[h+2])
       assert torch.equal(z[h+2][:,:,~mask],skips[h+2][:,:,~mask])
      outs.append(m.cnn.decoder(z)[0])
     logits=torch.cat(outs,0).float().cpu().numpy()
    buf[(slice(None),)+sl]+=logits*weight
    cnt[sl]+=weight
   assert cnt.min()>0
   on,*off=np.split(buf/cnt,1+len(cs))
   err=abs(on-ref['on']).max()
   assert err<1e-5,err
   assert np.isfinite(on).all() and np.isfinite(off).all()
   key=f'{k}-{j}-{step}'
   with (d/(key+'.part')).open('xb') as f:np.savez(f,seconds=time.monotonic()-now,keys=list(cs),points=list(cs.values()),off=off,err=err,k=k,starts=starts,step=step,sp=np.array(sp)*1e6,coords=coords)
   (d/(key+'.part')).rename(d/(key+'.npz'))
   print(key,starts,gt.max(),err,flush=True)
(d/'READY').touch()

