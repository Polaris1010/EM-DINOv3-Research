from pathlib import Path
import sys
v=Path(__file__).parent
a=v.parent/'v75'
sys.path.insert(0,str(a))
import runprobe
runprobe.out=v/'conv'
runprobe.out.mkdir(exist_ok=True)
src=(a/'features.py').read_text().split('import runprobe')[0]
src=src.replace('max_iter=300','max_iter=2000').replace('     w.writerow([k,l,task,len(y)',"""     pred=model.decision_function(x)
     lengths=np.array([len(y0) for X0,y0 in data[l,task,k]])
     grp=np.repeat(np.arange(len(lengths)),lengths)
     np.savez_compressed(runprobe.out/f'{name}_{l}_{task}_{k}.npz',y=y,grp=grp,pred=pred)
     print(name,l,task,k,len(y),model.n_iter_[0],flush=True)
     w.writerow([k,l,task,len(y)""")
exec(src)
runprobe.exec_features=exec_features
runprobe.fit=fit
for name in ('P0','Clean-C0_100k','Clean-C1_100k'):
 rng=np.random.default_rng(1912)
 runprobe.rng=rng
 run(name)
with (v/'conv_bootstrap.csv').open('x') as f:
 w=csv.writer(f);w.writerow('model layer task volume n window_groups dAUROC lo hi dAP lo_ap hi_ap'.split())
 for p in sorted(runprobe.out.glob('P0_*.npz')):
  l,t,k=p.stem[3:].split('_',2)
  z=np.load(p);g=z['grp'];y=z['y']
  for name in ['Clean-C0_100k','Clean-C1_100k']:
   q=np.load(p.with_name(p.name.replace('P0',name)))
   assert np.array_equal(y,q['y']) and np.array_equal(g,q['grp'])
   x=q['pred'];b=z['pred']
   def diff(i):return np.subtract(metric(y[i],x[i]),metric(y[i],b[i]))
   r=np.random.default_rng(20261015)
   ids=[np.flatnonzero(g==j) for j in np.unique(g)]
   boot=np.array([diff(np.concatenate([ids[i] for i in r.integers(len(ids),size=len(ids))])) for _ in range(200)])
   d=diff(slice(None))
   w.writerow([name,l,t,k,len(y),len(ids),d[0],*np.nanpercentile(boot[:,0],[2.5,97.5]),d[1],*np.nanpercentile(boot[:,1],[2.5,97.5])])
   f.flush()

