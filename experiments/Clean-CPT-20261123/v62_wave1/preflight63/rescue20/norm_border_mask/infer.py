"""Reuse frozen external23 inference body and historical FP16 inference autocast."""
import sys,os,json,hashlib,math,itertools,time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from inputs import bbox,out
sys.path.insert(0,str(Path.cwd()))
from real_fusion import base,RealGeometry,load_enc,patch,torch
name,key,tag=sys.argv[1:4]
root=Path('rescue20')
dest=out/(name+'_'+key+'_'+tag)
assert torch.cuda.device_count()==1
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.45)
assert tag in ['clean_mask','pad_orig','pad_mask','external_mask']
if tag=='external_mask':
 assert json.load(open(out/'gate.json'))['pass']
 props=json.load(open(root/'external22'/('input_'+key)/'props.json'))
else:
 assert key in ['jiang25_vol2','muller21_high_c1']
 props=bbox(key)
im=np.load(out/f'{key}_{tag}.npy',mmap_mode='r')
dest.mkdir(exist_ok=True)
assert not (dest/'READY').exists()
if name=='FG1_BF26_6k':
 ck=next((root/'FG1_CleanC0_100k_10k').glob('results/**/checkpoint_best.pth'))
 arm='N2'
else:
 meta=json.load(open(root/name/'DONE.json'));arm=meta['arm'];assert meta['actual']==10000
 ck=next((root/name).glob('results/**/checkpoint_final.pth')) if name=='FG1_BF26_10k' else root/name/'iteration_10000.pth'
with ck.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
if name=='FG1_BF26_6k':assert sha=='385a377d63b7a3032faeb3d8fa1e7a7a23f4f988c8a07b3c94882dc878cc64d9'
print(name,key,tag,arm,ck,sha)
cnn=base();cnn.decoder.deep_supervision=False
model=cnn if arm=='N0' else RealGeometry(cnn,load_enc({'N1':'P0','N2':'Clean-C0_100k'}[arm],dest))
model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['network_weights'],strict=True)
model.eval()
source=Path('external23.py').read_text()
assert hashlib.sha256(source.encode()).hexdigest()=='694d2945c7bc1a1d6a32630ab417f36f04f5079fe2ad7a88af8498bb1b5a0e0b'
exec(source[source.index('def starts'):source.index('@torch.inference_mode')])
exec('@torch.inference_mode()\ndef predict():\n    t=time.time()\n'+source[source.index('    orig=im.shape'):source.index('name_global=name')].replace('orig=im.shape','global im\n    orig=im.shape'))
t=time.time()
p,b=predict()
assert np.isfinite(p).all() and np.isfinite(b).all()
for key2,x in [('fg',p),('edge',b)]:np.save(dest/(key2+'.npy'),x)
(dest/'READY').write_text(json.dumps(dict(sha=sha,seconds=time.time()-t,peak=torch.cuda.max_memory_reserved()/2**30)))
print('READY',dest)
