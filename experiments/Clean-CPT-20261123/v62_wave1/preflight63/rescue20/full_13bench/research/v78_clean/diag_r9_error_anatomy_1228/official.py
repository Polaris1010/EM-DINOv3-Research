from core import *
import numpy as np,scipy.ndimage as nd,cc3d,nibabel as nib,zipfile,io,traceback,hashlib
E=Path(os.environ['e'])
dev=B.parents[1]/'v76/ME2_official_dev_23_11/v24576012'
with zipfile.ZipFile(dev/'metadata.zip') as zz:
 cases={i['case_id']:i for i in csv.DictReader(io.StringIO(zz.read('case_manifest.csv').decode('utf-8-sig'))) if i['split']=='val' and i['case_id'] in V}
assert sorted(V)==sorted(cases)
def gt(c):
 assert c in V
 def field(n):return np.ascontiguousarray(np.asarray(nib.load(dev/Path(cases[c][n]).name).dataobj).T)
 a=field('instances')
 valid=field('mask')>0 if cases[c]['mask'] else None
 if valid is not None:a[~valid]=0
 return a,valid
def probs(m,c):
 assert m in M and c in V
 root=(E if m=='H-15' else B)/'cache'/(m+'_'+c)
 return [np.load(root/f'{i}.npy',mmap_mode='r') for i in range(3)]
f=Path(os.environ['dec']).read_text()
exec(f[f.index('def drop('):f.index('def bridges(')])
def run(task):
 m,c=task;key=m+'_'+c
 if (D/(key+'.ok')).exists():return
 print('start',key,time.ctime(),flush=True)
 b,x,d=probs(m,c)
 fg=b>.5;seeds,count=nd.label((b>.85)&(x<.5)&(d>.25),np.ones((3,3,3)),output=np.int32)
 del b,x
 drop(seeds,20);seeds[~fg]=0
 pred=cc3d.connected_components(bounded_bcd(d,seeds,fg),connectivity=6,out_dtype=np.uint32)
 del fg,seeds,d
 s,g,t,p,S,n=load(m,c,'V0')
 assert count==s['seedCC']
 big=np.bincount(pred.ravel())
 truth,valid=gt(c)
 assert truth.shape==pred.shape
 if valid is not None:pred[~valid]=0
 z=np.bincount(pred.ravel(),minlength=len(big));z[0]=0
 assert (z>0).sum()==s['pred']
 counts=Counter()
 for i,j in zip(truth,pred):
  ix=(i>0)&(j>0)
  a,b=np.unique((i[ix].astype('int64')<<32)+j[ix],return_counts=True)
  counts.update(dict(zip(a.tolist(),b.tolist())))
 assert counts==Counter({(i<<32)+j:h for i,q in g.items() for j,h in q.items()})
 s1,g1,t1,p1,_,_=load(m,c,'V15')
 z1=z*(big>=s['K'])
 assert (z1>0).sum()==s1['pred'] and {j:w for j,w in p.items() if z1[j]}==p1
 assert len(big)<65535
 np.savez_compressed(key+'.ids.npz',pred=pred.astype(np.uint16),z=z,z1=z1)
 (D/(key+'.ok')).write_text(str(count))
 print('end',key,time.ctime(),flush=True)
def safe(task):
 try:run(task)
 except Exception:print(task,traceback.format_exc(),flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(9) as pool:list(pool.map(safe,[(m,c) for c in ['me2-beta_val01','me2-mossy_val01','me2-jurkat_val01']+[k for k in V if k.split('_')[0] not in ['me2-beta','me2-mossy','me2-jurkat']] for m in M]))

