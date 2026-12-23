from p76 import *
import itertools
torch.set_num_threads(2)
d=A/'paired'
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
  rng=np.random.default_rng(20261015+i)
  for j,(raw,gt,lab,starts) in enumerate(itertools.islice(get(k,rng),4)):
   x=torch.from_numpy(raw)[None,None].cuda()
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    on=m(x)[0].float().cpu().numpy()
    off=m.cnn(x)[0].float().cpu().numpy()
   assert np.isfinite(on).all() and np.isfinite(off).all()
   key=f'{k}-{j}-{step}'
   with (d/(key+'.part')).open('xb') as f:np.savez(f,on=on,off=off,gt=gt,lab=lab,k=k,starts=starts,step=step,sp=np.array(sp)*1e6,**features)
   (d/(key+'.part')).rename(d/(key+'.npz'))
   print(key,starts,gt.max(),abs(on-off).mean(),flush=True)
(d/'READY').touch()

