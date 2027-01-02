from vol import *
from independent import *
from pathlib import Path
assert not os.environ.get('CUDA_VISIBLE_DEVICES')
out=Path('f5/instance_masks');out.mkdir(exist_ok=True)
planes=tab('f5/planes.csv')
def run(s):
 m='PH-'+str(s)
 f=Path('audit')/(m+'_masks.csv')
 if f.exists():
  assert len(tab(f))==220
  return
 rows=[]
 for k in keys:
  cases=[r for r in planes if r['case']==k]
  assert len(cases)==5
  g3=np.asanyarray(rs.nib.load(paths(k)[1]).dataobj).T;v=mask(k)
  for r in cases:
   z=r['z'];sid=k+'_'+z;d=X/'f5'/m;rec=read(d/(sid+'.json'))
   u=int(r['native']);g=g3[u];ok=v[u] if v is not None else np.ones(g.shape,bool)
   for c in ('REAL','REPEAT'):
    p=d/(sid+'_'+c+'.npy');assert sha(p)==rec[c]
    for name,b in solve2(np.load(p)):
     file=out/(m+'_'+sid+'_'+c+'_'+name[:2]+'.npz')
     if not file.exists():
      t=file.with_suffix('.part')
      with t.open('wb') as fp:np.savez_compressed(fp,instance=b)
      t.replace(file)
     with np.load(file) as fp:x=fp['instance']
     assert np.array_equal(x,b)
     gg,pp,h=counts(g[ok],x[ok]);z0,d0=independent(gg,pp,h)
     rows.append(dict(model=m,case=k,z=z,context=c,view=name,hash=sha(file),GT=len(gg),pred=len(pp),TP=len(d0),PQ=z0['PQ'],mSA=z0.get('mSA')))
  del g3,v,g,ok
  print(m,k,len(rows))
 assert len(rows)==220;write(f,rows)
def compare():
 key=lambda r:tuple(str(r[x]) for x in ('model','case','z','context','view'))
 ref={key(r):r for r in tab('f5/per_plane.csv') if r['GTpolicy']=='native'}
 checks=[]
 for s in (15,16,17):
  for r in tab('audit/PH-'+str(s)+'_masks.csv'):
   v=ref[key(r)]
   assert all(int(v[k])==int(r[k]) for k in ('GT','pred','TP'))
   err=max(abs(float(v[k])-float(r[k])) if r[k] and v[k] else 0 if r[k]==v[k] else 1 for k in ['PQ','mSA'])
   checks.append(dict(model=r['model'],case=r['case'],z=r['z'],context=r['context'],view=r['view'],error=err))
 assert len(ref)==len(checks)==660 and max(r['error'] for r in checks)<1e-10
 write('audit/ph_pixel_check.csv',checks);print('pixel match',len(checks))
for s in sys.argv[1:]:
 if s=='compare':compare()
 else:run(int(s))
