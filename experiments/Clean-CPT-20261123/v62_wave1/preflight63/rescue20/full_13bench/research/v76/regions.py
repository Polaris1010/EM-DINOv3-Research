from graph76 import *
from scipy.special import expit
def box(center,radius,shape):
 return tuple(slice(max(0,i-j),min(n,i+j+1)) for i,j,n in zip(center,radius,shape))
def faces(arr):
 return np.unique(np.concatenate([np.take(arr,[0,-1],axis=i).ravel() for i in range(3)]))
def proposals(gt,on,off):
 # training only, identical intervention positions across steps
 ok=np.ones(gt.shape,bool)
 ok[:8]=ok[-8:]=False;ok[:,:16]=ok[:,-16:]=False;ok[:,:,:16]=ok[:,:,-16:]=False
 f=gt>0
 adj=ndi.maximum_filter(gt,footprint=ndi.generate_binary_structure(3,1))
 other=ndi.minimum_filter(np.where(f,gt,1e9),footprint=ndi.generate_binary_structure(3,1))
 dist=ndi.distance_transform_edt(f)
 fields={'touch':f&(adj!=other),'thin':f&(dist<=2),'fp':~f&(on[0]>.7),'normal':f&(on[0]>.95)&(off[0]>.95),'diff':abs(on[0]-off[0])>.25}
 rng=np.random.default_rng(20261015)
 for tag,v in fields.items():
  q=np.flatnonzero(v&ok)
  if len(q):yield tag,np.unravel_index(rng.choice(q),gt.shape)
def local_loss(logits,y):
 b,c,d=logits
 vals=np.logaddexp(0,logits[:2])-logits[:2]*y[:2]
 return np.concatenate((vals,.5*(expit(d)-y[2])[None]**2))
def inspect(gt,pr,cutoff,sp):
 seg,_=reconstruct(pr,cutoff,sp)
 return graph(gt,seg)[0]
def affected(gt,on,off,omega,t):
 union=(gt>0)|(on[0]>t)|(off[0]>t)
 cc,n=ndi.label(union,structure=np.ones((3,3,3)))
 ids=np.unique(cc[omega]);ids=ids[ids!=0]
 if not len(ids):return None
 keep=np.isin(cc,ids)
 clinched=np.intersect1d(ids,faces(cc)).size>0
 y=np.where(keep,gt,0)
 if np.intersect1d(np.unique(y[y>0]),np.unique(gt[~keep])).size:clinched=True
 return keep,y,clinched

