from core import *
Y=Path(os.environ['b'])
from importlib.metadata import version
assert not os.getenv('CUDA_VISIBLE_DEVICES')
fold=read(R/'DATA_MANIFEST.json')['fold']
for ss in (fold,read(T.parent/'splits_final.json')[0],read(rs.D/'splits_final.json')[0]):
 for i,l in rs.fold.items():assert sorted(ss[i])==l
assert not set(fold['train'])&set(V)
manifest=Path.cwd().parents[3]/'cem_mitolab_three_20261118/manifest.json'
v=read(manifest);cem=[(n,x[0]) for n in sorted(set(v['groups'])-set(v['validation'])) for x in v['groups'][n]]
assert len(set(cem))==len(cem)==20447
save=dict(fold=rs.fold,cem_hash=sha(manifest),cem_list=digest(cem),n=len(cem),head='unverified',ref='fb875005',sources={t.name:sha(t) for t in (Y/'source/original').iterdir()},deps={n:version(n) for n in ['torch','scipy','numpy']},settings='R11 S1 L1 BF16 SGD; B>.85 C<.5 D>.25 FG>.5; min20 CC26; V15 ceil15M pre-ROI; V0 primary source8')
assert all(save[t]==read(Path(os.environ['e'])/'protocol.json')[t] for t in ('fold','cem_hash','cem_list'))
dump(Y/'protocol.json',save)
print('split and cem PASS',flush=True)
rows=[]
for k in V+rs.fold['train']:
 rs.check(k)
 rows.append(dict(case=k,split=rs.cases[k]['split'],spacing=spacing(k).tolist(),hashes=[rs.sums[rs.cases[k][n]] for n in ['image','instances','mask'] if rs.cases[k][n]],data=sha(T/(k+'.npy')),label=sha(T/(k+'_seg.npy'))))
 if k in V:assert rows[-1]['data']==read(U/'protocol.json')['inputs'][k]['input_sha']
 table(Y/'audit/inputs.csv',rows)
 print(k)
dump(Y/'status/data_ok',dict(n=len(rows)))
