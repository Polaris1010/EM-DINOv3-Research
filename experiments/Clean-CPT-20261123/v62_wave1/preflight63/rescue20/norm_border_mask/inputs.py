"""Run from preflight63. Only writes the new study. No GT access."""
from pathlib import Path
import numpy as np,json,sys,pickle
from scipy import ndimage as nd
import zarr
D=Path.cwd()
out=D/'rescue20/norm_border_mask'
pre=D.parent/'bc_full2/nnUNet_preprocessed/Dataset962_BCFull'
plans=json.loads((pre/'nnUNetPlans.json').read_text())
cfg=plans['configurations']['3d_fullres']
src=D.parents[3]
def data(k):
 r=next(x for x in json.load(open(D.parents[1]/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json')) if x['volume_id']==k)
 return zarr.open_group(str(src.parent/'MitoVerse_data'/r['zarr']),mode='r')
def bbox(k):
 return pickle.load(open(pre/'nnUNetPlans_3d_fullres'/f'{k}.pkl','rb'))
def border(a):
 m=np.empty(a.shape,bool)
 for sl,d in zip(a,m):
  z=sl==0
  if not z.any():d.fill(False);continue
  y,n=nd.label(z)
  b=np.zeros(n+1,bool)
  for v in [y[0],y[-1],y[:,0],y[:,-1]]:b[v]=True
  b[0]=False
  d[:]=b[y]
 return m
def stats(a,mask):
 h=np.zeros(256,np.int64)
 for t,m in zip(a,mask):h+=np.bincount(t[~m],minlength=256)
 x=np.arange(256);u=h@x/h.sum()
 return float(u),float(np.sqrt(h@((x-u)**2)/h.sum()))
def make(k):
 from nnunetv2.preprocessing.resampling.default_resampling import resample_data_or_seg_to_shape
 pr=bbox(k);bb=tuple(slice(*v) for v in pr['bbox_used_for_cropping'])
 a=data(k)['img'][bb]
 assert a.dtype==np.uint8
 ref=np.load(pre/'nnUNetPlans_3d_fullres'/f'{k}.npy',mmap_mode='r')[0]
 base=border(a)
 print(k,a.shape,'natural',base.mean(),flush=True)
 H,W=a.shape[1:]
 y,x=np.mgrid[-1:1:complex(H),-1:1:complex(W)]
 # Smooth wavy aperture, set area by raw pixels only. Retain 27% of the crop.
 theta=np.arctan2(y,x)
 radial=(x*x+y*y)/(1+.15*np.sin(5*theta)+.10*np.cos(3*theta))**2
 area=(~base).sum(0)
 ii=np.argsort(radial.ravel())
 u=np.cumsum(area.ravel()[ii])
 lim=radial.ravel()[ii[min(len(ii)-1,int(np.searchsorted(u,.27*a.size)))]]
 aperture=radial<=lim
 np.save(out/(k+'_support.npy'),aperture)
 for artificial in [False,True]:
  raw=a.copy()
  if artificial:raw[:,~aperture]=0
  m=border(raw) if artificial else base
  frac=float(m.mean())
  if artificial:assert .70<=frac<=.75,frac
  for corrected in ([False,True] if artificial else [True]):
   tag=('pad' if artificial else 'clean')+('_mask' if corrected else '_orig')
   use=corrected and frac>.05
   f=raw.astype('f4')
   mu,sd=stats(raw,m) if use else (float(f.mean()),float(f.std()))
   print(k,tag,frac,mu,sd,use,flush=True)
   info=dict(fraction=frac,mu=mu,sd=sd,masked=use,reuse=not artificial and not use)
   if not info['reuse']:
    f-=mu;f/=sd
    b=resample_data_or_seg_to_shape(f[None],np.array(ref.shape),pr['spacing'],cfg['spacing'],**cfg['resampling_fn_data_kwargs'])[0]
    assert b.shape==ref.shape and np.isfinite(b).all()
    np.save(out/f'{k}_{tag}.npy',b)
    del b
   del f
   (out/f'{k}_{tag}.json').write_text(json.dumps(info))
if __name__=='__main__':
 sys.path.append(str(src/'frontier_baselines_20261202/envs/nnunet/lib/python3.11/site-packages'))
 make(sys.argv[1])
