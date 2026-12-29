from base8 import *
assert not os.getenv('CUDA_VISIBLE_DEVICES')
rows=[]
for m in ['HN-15','ZIB-15','ZIB-16','HN-16']:
 k='me2-beta_val01'
 if not (rel(m,k)/'ready').exists():continue
 arr=[np.load(rel(m,k)/f'{j}.npy',mmap_mode='r') for j in range(3)]
 cnt=np.zeros(6,dtype=np.int64)
 peak=[];bc_peak=-1
 for b,c,d in zip(*arr):
  assert np.isfinite(b).all() and np.isfinite(c).all() and np.isfinite(d).all()
  bc=(b>.85)&(c<.5)
  cnt+=np.array([(b>.5).sum(),(b>.85).sum(),(c<.5).sum(),bc.sum(),(d>.25).sum(),(bc&(d>.25)).sum()])
  peak.append(d.max())
  if bc.any():bc_peak=max(bc_peak,float(d[bc].max()))
 row=dict(model=m,case=k,**dict(zip(['fg','b','c','bc','d','bcd'],map(int,cnt))),peak=float(max(peak)),candidate_peak=bc_peak if bc_peak>=0 else None)
 if scorefile(m,k).exists():
  z=read(scorefile(m,k))[0]
  assert bool(z['seedCC'])==bool(row['bcd'])
 print(row,flush=True)
 rows.append(row)
if rows:table(Y/'audit'/('beta_gates_'+str(os.getpid())+'.csv'),rows)

