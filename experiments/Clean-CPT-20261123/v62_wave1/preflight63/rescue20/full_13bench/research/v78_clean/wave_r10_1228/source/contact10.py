from base8 import *
assert not os.getenv('CUDA_VISIBLE_DEVICES')
records=[]
for k in rs.fold['train']:
 x=np.load(Y/'cache'/(k+'.npy'),mmap_mode='r')
 t=np.load(T/(k+'_seg.npy'),mmap_mode='r')[0]
 total=bad=notC=0
 for st in range(0,len(x),12):
  off=max(0,st-1);sl=slice(off,st+13);ids=x[sl]
  mask=np.zeros_like(ids,bool)
  for axis in range(3):
   a=ids.swapaxes(0,axis);v=mask.swapaxes(0,axis)
   p=(a[1:]!=a[:-1])&(a[1:]>0)&(a[:-1]>0)
   v[1:]|=p;v[:-1]|=p
  y=t[st:st+12][mask[st-off:st-off+12]]
  total+=len(y);bad+=np.count_nonzero(y&4095);notC+=np.count_nonzero((y&8192)==0)
 records.append(dict(case=k,contact=total,D_nonzero=bad,C_absent=notC))
 table(Y/'audit/training_contacts.csv',records)
 print(k,total,bad,notC)
assert not sum(r['D_nonzero']+r['C_absent'] for r in records)
print('full preaugmentation touch checks passed',sum(r['contact'] for r in records))

