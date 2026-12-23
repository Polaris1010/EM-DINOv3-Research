from probe import *
import collections
torch.set_num_threads(2)
for name in ['Clean-C0_100k','P0']:
 enc=load_enc(name,out)
 for k in split['val']:
  r=meta[k]
  g=zarr.open_group(str(B.parent/'MitoVerse_data'/r['zarr']),mode='r')
  assert 'mask' not in g
  sp=r['spacing_zyx_nm']
  assert sp==list(g.attrs['mitoverse']['voxel_nm'])[::-1]
  z,h,w=g['mito'].shape
  acc=collections.defaultdict(list)
  for i in range(z):
   img=g['img'][i].astype('f')
   ids=g['mito'][i]
   xs=[];ij=[]
   for y in range(0,h,256):
    for x in range(0,w,256):
     ij.append((y,x))
     xs.append(img[min(h-256,y):min(h,y+256),min(w-256,x):min(w,x+256)])
   t=torch.from_numpy(np.stack(xs)).cuda()
   t=(t-t.mean((1,2),keepdim=True))/t.std((1,2),keepdim=True).clamp_min(1e-6)
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    feat=enc.get_intermediate_layers(t[:,None].repeat(1,3,1,1),n=layers)
   if i:
    m=(ids>0)&(prev>0)
    acc['y'].append((ids!=prev)[m])
    acc['gray'].append(abs(img-raw)[m]*sp[1]/sp[0])
    for l,a,b in zip(layers,feat,last):
     d=np.zeros_like(img)
     for j,(y,x) in enumerate(ij):
      yy,xx=np.where(m[y:y+256,x:x+256])
      if not len(yy):continue
      xy=np.stack([xx+max(0,x+256-w),yy+max(0,y+256-h)],1)
      v=torch.stack([a[j],b[j]]).transpose(1,2).reshape(2,-1,16,16).float()
      for idx in np.array_split(np.arange(len(yy)),1+len(yy)//2048):
       grid=(torch.tensor(xy[idx],device='cuda').float()+.5)/128-1
       p,q=F.grid_sample(v,grid[None,None].expand(2,-1,-1,-1),padding_mode='border',align_corners=False)[:,:,0]
       d[y+yy[idx],x+xx[idx]]=(1-F.cosine_similarity(p,q,dim=0)).cpu().numpy()
     acc[l].append(d[m]*sp[1]/sp[0])
   prev,raw,last=ids,img,feat
   if i%50==0:print(k,name,i,z,flush=True)
  exec(open(A/'finish_dense.py').read())

