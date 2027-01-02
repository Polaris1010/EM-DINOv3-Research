from core import *
import numpy as np,torch,tifffile
PF=B.parents[3]
cem=Y/'source/cem10.py'
os.chdir(PF)
ns=dict(__file__=str(cem),__name__='replay');exec(compile(cem.read_text(),str(cem),'exec'),ns)
os.chdir(X);torch.set_num_threads(1)
dig=lambda v:hashlib.sha256(v).hexdigest()
ch=sorted(range(5000),key=lambda i:dig('/'.join(ns['items'][ns['order'][i]]).encode()))[:32]
ns['order']=ns['order'][ch]

assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
known=tab('f1/input_checks.csv');stage=[];h={r['id']:r for r in tab('f1/tensor_checks.csv') if r['layer']=='40'}
assert len(known)==len(h)==32
def digx(x):return dig(np.ascontiguousarray(x).tobytes())
for i in range(16):
 for j in (0,1):
  key='/'.join(ns['items'][ns['order'][2*i+j]])
  assert dig(key.encode())==known[2*i+j]['id']
 def upstream(v):
  return ns['batch'](i,dict(data=torch.full((2,1,80,160,192),v),target=[torch.full((2,1,80//k,160//k,192//k),v) for k in (1,2,4,8)]))
 a,b=upstream(0.),upstream(99.)
 assert torch.equal(a['data'],b['data']) and all(torch.equal(s,t) for s,t in zip(a['target'],b['target']))
 for j,k in enumerate(a['keys']):
  uid=dig(k.encode());im=tifffile.imread(ns['src']/k.split('/')[0]/'images'/k.split('/')[1])
  pre=torch.nn.functional.interpolate(torch.from_numpy(im.astype('f'))[None,None],(160,192),mode='bilinear',align_corners=False)[0,0].numpy()
  zz=a['data'][j,0].numpy();assert digx(zz[40])==h[uid]['CNN_sha']
  for idx,v in enumerate((a,b)):
   cc=v['data'][j,0].numpy()
   for st,x in (('raw_YX',im),('resized_YX',pre),('cnn_ZYX',cc),('vfm_Z3YX',np.repeat(cc[:,None],3,axis=1))):
    stage.append(dict(uid=uid,stage=st,shape=x.shape,hash=digx(x),mu=np.mean(x),sd=np.std(x),mode='CEM bypass, upstream '+['zero','sentinel'][idx],actual_CEM_aug='none',target=digx(v['target'][0][j].numpy()),adj_max=0 if x.ndim>=3 else None))
write('f1/stage_hashes.csv',stage)
print(len(stage))

