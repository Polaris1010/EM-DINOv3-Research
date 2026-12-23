from p76 import *
from scipy.optimize import minimize
from scipy.special import expit
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.5)
for n,run in enumerate(['N0_BCD_10k','N2_FG0_BCD_10k','FG1_BCD_10k']):
 path=A/f'dcal_{n}.json'
 if path.exists():continue
 net=base();net.decoder.deep_supervision=False
 if n:net=RealGeometry(net,load_enc('Clean-C0_100k',A/('fitrun'+str(n))))
 net.cuda().eval()
 net.load_state_dict(torch.load(R/run/'iteration_10000.pth',map_location='cpu',weights_only=False)['network_weights'],strict=True)
 xx=[];yy=[];keys=[]
 for i,k in enumerate(train):
  import itertools
  for x,g,lab,origin in itertools.islice(get(k,np.random.default_rng(20261015+i)),4):
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    logit=net(torch.from_numpy(x)[None,None].cuda())[0,2].float().cpu().numpy()
   mask=(lab&4096)>0
   xx.append(logit[mask][::17]);yy.append((lab[mask][::17]&4095)/4095);keys.append(k)
 def fun(z):return np.mean([np.mean((expit(z[0]*x+z[1])-y)**2) for x,y in zip(xx,yy)])
 res=minimize(fun,[1.,0.],method='Powell',bounds=[(.2,4.),(-3,3)])
 assert res.success
 data=dict(model=run,keys=keys,a=float(res.x[0]),b=float(res.x[1]),raw=float(fun([1.,0.])),fitted=float(res.fun))
 print(data,flush=True)
 with path.open('x') as f:json.dump(data,f)
 del net

