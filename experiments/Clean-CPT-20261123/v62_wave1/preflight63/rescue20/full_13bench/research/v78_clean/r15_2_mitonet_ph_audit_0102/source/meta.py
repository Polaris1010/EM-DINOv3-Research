from dat152 import *
import tifffile
assert not os.getenv('CUDA_VISIBLE_DEVICES')
def stats(k,d,x,y,mask,s):
 assert x.shape==y.shape
 assert x.dtype.kind in 'ui' and x.max()<=65535
 h=np.zeros(65536,np.int64);ids=set();fg=n=0
 for j in range(len(x)):
  ar=x[j];v=y[j] if mask is None else y[j][mask[j]>0]
  h+=np.bincount(ar.ravel(),minlength=65536)
  n+=v.size;fg+=int(np.count_nonzero(v));ids.update(map(int,np.unique(v)))
 c=h.cumsum()
 def pct(q):
  a=(x.size-1)*q;i=int(a)
  return c.searchsorted(i+1)*(1-a+i)+c.searchsorted(min(i+2,x.size))*(a-i)
 r=dict(case=k,track=d,shape=x.shape,dtype=str(x.dtype),spacing_nm=s or 'MISSING',gt=len(ids-{0}),foreground=fg/n,valid=n,**{l:pct(q) for l,q in zip(['min','p1','p50','p99','max'],[0,.01,.5,.99,1])})
 return r
rows=[]
for i in tm:
 assert sha(i['image'])==i['image_sha'] and sha(i['label'])==i['gt_sha']
 rows.append(stats(i['image_id'],'TEM',tifffile.imread(i['image']),tifffile.imread(i['label']),None,i['spacing']))
print('TEM',len(rows))
write('audit/meta_tem.csv',rows)
for k in beta+mb:
 assert budget()['safe']>50
 rows.append(stats(k,'Beta' if k in beta else 'MB',load(k,'image'),load(k,'instances'),load(k,'mask'),ts.spacing(k) if k in beta else sp[k]))
 print(rows[-1]);write('audit/metadata_progress.csv',rows)
assert len(rows)==109
write('s0_metadata.csv',rows)

