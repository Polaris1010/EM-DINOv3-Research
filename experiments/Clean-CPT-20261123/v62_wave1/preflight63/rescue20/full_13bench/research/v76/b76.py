from compete import *
torch.set_num_threads(2)
enc=load_enc('Clean-C0_100k',out)
for k in split['train']+split['val']:
 start=time.time()
 cache=[]
 for z,img,ids,ok,sp in sample(k):
  x=torch.from_numpy(img).cuda()
  x=(x-x.mean((1,2),keepdim=True))/x.std((1,2),keepdim=True).clamp_min(1e-6)
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   feat=enc.get_intermediate_layers(x[:,None].repeat(1,3,1,1),n=[23])[0]
  for direction in range(2):
   yy,xx,j,f,rad=match(feat.flip(0) if direction else feat,img[::1-2*direction],sp)
   a,b=ids[::1-2*direction,yy,xx]
   valid=ok[:,yy,xx].all(0)&(a>0)&ok[1-direction,yy[j],xx[j]].all(1)
   good=(b[j]==a[:,None])
   same=(a==b)
   thin=ndi.distance_transform_edt(ids[direction]>0)[yy,xx]<4
   pile=ndi.maximum_filter(ids[direction],size=17)[yy,xx]!=ndi.minimum_filter(np.where(ids[direction]>0,ids[direction],1e9),size=17)[yy,xx]
   ends=~np.isin(a,ids[1-direction][ok[1-direction]])
   cache.append(np.column_stack([f,~same,b>0,good[:,0],good.any(1),thin,pile,ends,a,np.full(len(a),z),np.full(len(a),direction)])[valid])
 if not cache:continue
 data=np.concatenate(cache)
 np.savez_compressed(out/(k+'.npz'),data=data,spacing=sp,radius=rad,elapsed=time.time()-start,peak=torch.cuda.max_memory_reserved()/2**30)
 print(k,data.shape,rad,time.time()-start,flush=True)

