from widepatch import *
import itertools
torch.set_num_threads(2)
d=A/'wide'
d.mkdir(exist_ok=True)
m=RealGeometry(base(),load_enc('Clean-C0_100k',d)).cuda().eval()
m.cnn.decoder.deep_supervision=False
features={}
def hook(mod,args,result):
 features['cnn']=args[1][0][0,:8].float().cpu().numpy()
 features['frozen']=args[0][-1][0,:,:,:16].reshape(80,10,12,16).permute(3,0,1,2).float().cpu().numpy()
m.fusion.register_forward_hook(hook)
for step in [10000,6000,2000]:
 state=torch.load(R/'FG1_BCD_10k'/f'iteration_{step}.pth',map_location='cpu',weights_only=False)['network_weights']
 m.load_state_dict(state,strict=True)
 del state
 for i,k in enumerate(train):
  rng=np.random.default_rng(20261223+i)
  for j,(raw,gt,lab,starts) in enumerate(itertools.islice(get(k,rng),3)):
   sub=[80,160,192]
   coords=list(itertools.product(*[[0,n-h] if n>h else [0] for n,h in zip(raw.shape,sub)]))
   buf=np.zeros((6,*raw.shape),'f')
   cnt=np.zeros(raw.shape,'f')
   weight=1.
   for j0,n in enumerate(sub):
    sh=[1]*3;sh[j0]=n
    weight=weight*np.exp(-.5*((np.arange(n)-(n-1)/2)/(n/8))**2).reshape(sh)
   for loc in coords:
    sl=tuple(slice(l,l+n) for l,n in zip(loc,sub))
    x=torch.from_numpy(raw[sl])[None,None].cuda()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
     logits=torch.cat([m(x)[0],m.cnn(x)[0]],0).float().cpu().numpy()
    buf[(slice(None),)+sl]+=logits*weight
    cnt[sl]+=weight
   assert cnt.min()>0
   on,off=np.split(buf/cnt,2)
   assert np.isfinite(on).all() and np.isfinite(off).all()
   key=f'{k}-{j}-{step}'
   with (d/(key+'.part')).open('xb') as f:np.savez(f,on=on,off=off,gt=gt,lab=lab,k=k,starts=starts,step=step,sp=np.array(sp)*1e6,coords=coords)
   (d/(key+'.part')).rename(d/(key+'.npz'))
   print(key,starts,gt.max(),abs(on-off).mean(),flush=True)
(d/'READY').touch()

