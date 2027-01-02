from core import *
import numpy as np,torch,tifffile
PF=B.parents[3]
cem=Y/'source/cem10.py'
inputs=[cem,W/'source/cem10.py',B.parent/'v77_official_me2_cem/official_retry1/cem.py',PF.parent/'fusion_check.py',PF/'real_fusion.py',Y/'source/train11.py',Y/'source/loss10.py',W/'source/train10.py',R/'source/temrun.py']
inputs+=[r/'source/patched'/f'{arm}-{i}.py' for r,arms,ii in [(V,['H','PH'],[15,16]),(W,['IB','PIB','ZIB'],[15,16]),(Y,['H','PH','IB','PIB','ZIB'],[17])] for arm in arms for i in ii if (r/'source/patched'/f'{arm}-{i}.py').is_file()]
write('f1/train_path.csv',[dict(file=str(f.relative_to(B) if f.is_relative_to(B) else f.name),line=j,text=l.strip(),sha=sha(f)) for f in inputs for j,l in enumerate(f.read_text().splitlines(),1) if any(s in l for s in ['batch(','cem','data=','interpolate','x.mean','v[:,:,','train_step','repeat(','expand(','get_intermediate','cnn.encoder','self.n+1','zero','mask','is3d','target=','logits','valid','ignore'])])
os.chdir(PF)
ns=dict(__file__=str(cem),__name__='replay');exec(compile(cem.read_text(),str(cem),'exec'),ns)
os.chdir(X);torch.set_num_threads(1)
dig=lambda v:hashlib.sha256(v).hexdigest()
ch=sorted(range(5000),key=lambda i:dig('/'.join(ns['items'][ns['order'][i]]).encode()))[:32]
ns['order']=ns['order'][ch]
rows=[];stats=[]
for i in range(16):
 a=ns['batch'](i,dict(data=torch.empty(2,1,80,160,192),target=[torch.empty(2,1,80//k,160//k,192//k) for k in (1,2,4,8)]))
 data=a['data']
 for y in a['target']:
  assert torch.nonzero(y.abs().sum((0,1,3,4))).flatten().tolist()==[y.shape[2]//2]
 for j,key in enumerate(a['keys']):
  raw=tifffile.imread(ns['src']/key.split('/')[0]/'images'/key.split('/')[1]).astype('f')
  z=(raw-raw.mean())/max(raw.std(),1e-8)
  z=torch.nn.functional.interpolate(torch.from_numpy(z)[None,None],(160,192),mode='bilinear',align_corners=False)[0,0].numpy()
  x=data[j,0].numpy()
  pre=torch.nn.functional.interpolate(torch.from_numpy(raw)[None,None],(160,192),mode='bilinear',align_corners=False)[0,0].numpy()
  rep=np.broadcast_to(pre,x.shape)
  stats.append(dict(id=dig(key.encode()),raw_shape=raw.shape,raw_mean=raw.mean(),raw_sd=raw.std(),resize_norm_order_MAE=abs(x[40]-z).mean(),repeat_norm_max=abs((rep-rep.mean())/max(rep.std(),1e-6)-x).max(),supervised='40',augmentation='on/off identical override after ME2 transforms',crop=0,pad=0))
  assert np.array_equal(x,np.broadcast_to(x[40],x.shape))
  for k,s in enumerate(x):
   rows.append(dict(id=dig(key.encode()),layer=k,CNN_sha=dig(s),VFM_sha=dig(np.tile(s,(3,1,1))),center_max=abs(s-x[40]).max(),adjacent_max=abs(s-x[k-1]).max() if k else None,unique_layers=1,zero_layers=80*int(not s.any()),constant_layers=80*int(s.std()==0),mean=s.mean(),var=s.var(),supervision=int(k==40)))
x=torch.arange(160).reshape(2,1,80,1,1)
assert x.transpose(1,2).reshape(-1,1,1,1).repeat(1,3,1,1)[:,2,0,0].tolist()==list(range(160))
write('f1/tensor_checks.csv',rows);write('f1/input_checks.csv',stats)
print(len(rows),np.mean([a['resize_norm_order_MAE'] for a in stats]),max(a['repeat_norm_max'] for a in stats))

