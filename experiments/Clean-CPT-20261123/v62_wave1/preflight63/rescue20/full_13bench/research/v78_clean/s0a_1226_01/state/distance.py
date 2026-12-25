import os,sys,csv,json,pickle,hashlib
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
W=Path(os.environ['w']);R=Path(os.environ['r'])
sys.path.insert(0,os.environ['d'])
from revised_sources import fold,check
root=R/'prepared/Dataset962_BCFull/nnUNetPlans_3d_fullres'
assert fold['train']==json.load(open(R/'DATA_MANIFEST.json'))['fold']['train']
def compute(k):
 assert k in fold['train'] and '_train' in k
 raw,im,*mask=check(k)
 ids=np.asarray(im.dataobj).transpose(2,1,0)
 y=np.load(root/(k+'_seg.npy'),mmap_mode='r')[0]
 with open(root/(k+'.pkl'),'rb') as f:props=pickle.load(f)
 coords=[a+np.minimum(b-a-1,((np.arange(n)+.5)*(b-a)/n).astype(int)) for (a,b),n in zip(props['bbox_used_for_cropping'],y.shape)]
 valid=fg=above=plus=minus=0;changed=set();allids=set()
 for z,i in enumerate(coords[0]):
  x=ids[i][np.ix_(*coords[1:])].astype('i4')
  a=y[z];ok=a>=16384;x[~ok]=0
  assert np.array_equal(x>0,ok&((a&4096)>0))
  valid+=int(ok.sum());fg+=int((x>0).sum())
  ct=np.zeros_like(ok)
  for l,r in [(np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])]:
   q=(x[l]>0)&(x[r]>0)&(x[l]!=x[r]);ct[l]|=q;ct[r]|=q
  for j,bb in enumerate(nd.find_objects(x),1):
   if bb is None:continue
   allids.add(j);obj=x[bb]==j
   t=nd.distance_transform_edt(np.pad(obj,1))[1:-1,1:-1]
   t[ct[bb]]=0
   p=np.rint(4095*t[obj]/max(1,t.max()))>1023
   q=(a[bb][obj]&4095)>1023
   above+=int(q.sum());plus+=int((p&~q).sum());minus+=int((~p&q).sum())
   if np.any(p!=q):changed.add(j)
 return dict(case=k,valid=valid,foreground=fg,above3=above,only2=plus,only3=minus,changed=len(changed),instances=len(allids),flip_fraction=(plus+minus)/max(fg,1))
for k in fold['train']:
 p=W/'cache'/(k+'.json')
 if not p.exists():
  row=compute(k);print(row,flush=True)
  tmp=p.with_suffix('.part');tmp.write_text(json.dumps(row));tmp.replace(p)

