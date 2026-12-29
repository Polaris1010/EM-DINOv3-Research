from regions10 import *
assert not os.environ.get('CUDA_VISIBLE_DEVICES')
assert os.uname().nodename=='mira-4090-9'
ms=['HN-15','HN-16','PIB-16','ZIB-15','ZIB-16']
assert all(m in jobs and read(Y/'status'/(m+'.json'))['stage']=='FORWARD_DONE' for m in ms)
assert len(V)==11 and all('_val' in k for k in V)
assert all((A/(k+'.npz')).exists() and (route(m,k)/'ready').is_file() and len(read(scorefile(m,k)))==2 for k in V for m in ms)
assert reserve('early_region_internal99')
print('START',os.getpid(),time.ctime(),mem(),ms)
for k in sorted(V,key=lambda s:'pyra_val' not in s):
 if not any(read(Y/'status'/(m+'.json'))['stage']=='TRAIN' for m in ['IB-15','IB-16','PIB-15']):break
 if mem()<285:break
 regions(k,ms)
 for m in ms:
  rows=read(A/(m+'_'+k+'.regions'))
  assert len(rows)==9 and all(r['model']==m and r['case']==k for r in rows)
 print('VERIFIED',k,time.ctime(),mem())
 time.sleep(25)
print('FINISHED',time.ctime())

