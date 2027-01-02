from dat152 import *
assert not os.getenv('CUDA_VISIBLE_DEVICES')
write('audit/tem_infer.csv',[{k:r[k] for k in ['image_id','image','image_sha']} for r in tm])
for k in beta+mb:
 p=Path('tmp')/(k+'.npy')
 x=load(k,'image')
 with p.with_suffix('.part').open('wb') as f:np.save(f,x)
 p.with_suffix('.part').rename(p)
 h=np.bincount(x.ravel(),minlength=256)
 m=dict(shape=x.shape,zspacing=ts.spacing(k)[0] if k in beta else sp[k][0],sha=sha(p),dtype=str(x.dtype),filename=p.name)
 save('tmp/'+k+'.json',m)
 if k in beta:
  a=(x==0);edge=np.concatenate([a[:,0].ravel(),a[:,-1].ravel(),a[:,:,0].ravel(),a[:,:,-1].ravel()])
  z=np.array([np.count_nonzero(y) for y in x])
  print(k,'zero',a.mean(),edge.mean(),np.count_nonzero(z==0),np.percentile(x[x>0],[1,25,50,75,99]))
  save('audit/'+k+'.json',dict(hist=h.tolist(),zero=a.mean(),edge_zero=edge.mean(),blank=int(np.count_nonzero(z==0)),nonzero_percentiles=np.percentile(x[x>0],[1,25,50,75,99]).tolist()))
  del a
 del x
 print(k,m['sha'][:12])

