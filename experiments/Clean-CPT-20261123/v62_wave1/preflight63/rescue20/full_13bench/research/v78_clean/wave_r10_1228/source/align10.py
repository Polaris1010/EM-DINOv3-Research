from core import *
import shutil
Y=Path(os.environ['w']); Q=Path(os.environ['b'])
old=read(Q/'protocol.json')
assert rs.fold==old['fold']==read(R/'DATA_MANIFEST.json')['fold'] or (rs.fold==old['fold'] and all(sorted(read(R/'DATA_MANIFEST.json')['fold'][k])==v for k,v in rs.fold.items()))
assert all(sorted(read(T.parent/'splits_final.json')[0][k])==v for k,v in rs.fold.items())
manifest=Path.cwd().parents[3]/'cem_mitolab_three_20261118/manifest.json'
v=read(manifest);cem=[(n,x[0]) for n in sorted(set(v['groups'])-set(v['validation'])) for x in v['groups'][n]]
assert len(set(cem))==len(cem)==20447 and sha(manifest)==old['cem_hash'] and digest(cem)==old['cem_list']
rows={i['case']:i for i in csv.DictReader((Q/'audit/inputs.csv').open())}
assert set(rows)==set(V+rs.fold['train'])
rec=[]
for k in rs.fold['train']+V:
 rs.check(k)
 q=rows[k]
 assert q['data']==sha(T/(k+'.npy')) and q['label']==sha(T/(k+'_seg.npy'))
 a,ok=gt(k,k not in V)
 mm=hashlib.sha256(ok.tobytes()).hexdigest()
 t=np.load(T/(k+'_seg.npy'),mmap_mode='r')[0]
 co=[lo+np.minimum(hi-lo-1,((np.arange(n)+.5)*(hi-lo)/n).astype(int)) for (lo,hi),n in zip(props(k)['bbox_used_for_cropping'],t.shape)]
 pos=np.ix_(*co);ids=a[pos];valid=ok[pos]
 assert ids.max()<32768 and ids.min()>=0
 assert np.array_equal(valid,t>=16384)
 assert np.array_equal(valid&(ids>0),(t&4096)>0)
 ids[~valid]=0
 fn=Y/'cache'/(k+'.npy')
 if k not in V:
  tmp=fn.with_suffix('.tmp.npy');np.save(tmp,ids.astype(np.int16));tmp.replace(fn)
 rec.append(dict(**q,roi=mm,id_max=int(ids.max()),aligned=sha(fn) if k not in V else 'validation'))
 print(k,ids.shape,ids.max(),flush=True)
 table(Y/'audit/inputs.csv',rec)
 del a,ok,ids,valid,t
dump(Y/'audit/data_ok',dict(n=len(rec),cem_hash=old['cem_hash'],inputs=sha(Y/'audit/inputs.csv')))

