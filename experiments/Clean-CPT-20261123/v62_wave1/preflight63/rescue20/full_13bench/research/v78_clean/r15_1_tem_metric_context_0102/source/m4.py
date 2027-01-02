from independent import *
import gc
A=B/'r14_ext_r7_v0_1231'
os.chdir(B.parents[3]);sys.path.append(str(B.parents[1]/'benchmark/v78_mb1_1226c'))
import mbdata
os.chdir(X)
def arrhash(a):return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()
def check(m,k,view,gt,pr):
 z=next(r for r in tab(R/'metrics/per_case.csv') if (r['model'],r['case'],r['view'])==(m,k,view))
 rows=[];g=Counter();p=Counter();h=Counter()
 for i,(a,b) in enumerate(zip(gt,pr)):
  gi,pi,hi=acc(a[None],b[None],None)
  g.update(gi);p.update(pi);h.update(hi)
  y=stat(gi,pi,hi)[0]['PQ'] if gi or pi else None
  c=stat(*acc(islands(a)[None],islands(b)[None],None))[0]['PQ'] if gi or pi else None
  rows.append(dict(model=m,case=k,view=view,z=i,Ngt=len(gi),Npred=len(pi),PQ=y,PQ4=c))
 r,d=independent(g,p,h)
 assert abs(r['PQ']-float(z['PQ']))<1e-9,(m,k,view,r['PQ'],z['PQ'])
 valid=[a for a in rows if a['PQ'] is not None]
 write('f3/slices/'+m+'_'+k+'_'+view+'.csv',rows)
 out=dict(model=m,case=k,view=view,M0=float(z['PQ']),M1=r['PQ'],M4=statistics.mean(a['PQ'] for a in valid) if valid else None,M4_split4=statistics.mean(a['PQ4'] for a in valid) if valid else None,n=len(rows),empty=len(rows)-len(valid),status='DIAGNOSTIC')
 save(X/'f3/slices'/(m+'_'+k+'_'+view+'.json'),out)
 print(m,k,view,len(rows),out['M4'])
def replay(m,k,gt):
 name=m+'_'+k
 if m=='uSAM2-APG':
  r=read(R/'rows'/(name+'.json'));p=Path(r['src']).parent/'ids.npy'
  assert sha(p)==r['views'][0]['pred_sha']
  check(m,k,'native',gt,np.load(p,mmap_mode='r'));return
 i0,i7=[read(A/'rows'/(ph+'_'+name+'.json')) for ph in ['R0','R7']]
 assert arrhash(gt)==i0['gt'][0]
 water=np.zeros(gt.shape,'i4')
 with np.load(A/'tmp/jobs'/(name+'.npz')) as z:water.ravel()[z['pos']]=z['id']
 assert arrhash(water)==i0['water']
 for r in i0['results']+i7['results']:
  view=r['view']
  if view=='R7-V0':
   d=(Y if m.endswith('17') else V if m.startswith('H-') else W)/'external/cache'/name
   b,c,dd=[np.load(d/f'{j}.npy',mmap_mode='r') for j in range(3)]
   q=np.empty(gt.shape,'i');s=np.empty(gt.shape,'?');weak=np.empty_like(s)
   for j,(bb,cc,ds) in enumerate(zip(b,c,dd)):
    s[j]=(bb>.85)&(cc<.50)&(ds>.25);weak[j]=(bb>.90)&(cc<.20)&(ds>.20)
   n=nd.label(s,np.ones((3,3,3)),output=q)
   cnt=np.bincount(q.ravel())
   for j,x in enumerate(q):
    x[cnt[x]<20]=0;weak[j]|=x>0
   assert arrhash(q)==i0['strong']==i7['strong']
   u,_=nd.label(weak,np.ones((3,3,3)),output=np.int32)
   lut=np.zeros(n+1,'i4')
   for a,t in zip(q,u):
    ok=a>0;lut[a[ok]]=t[ok];t[~ok]=0
   assert arrhash(u)==i7['marker']
   del q,u,weak,s,b,c,dd
   for a in water:a[:]=lut[a]
   assert arrhash(water)==i7['water']
  if view.endswith('V15'):
   cnt=np.bincount(pr.ravel())
   for sl in pr:sl[cnt[sl]<int(r['K'])]=0
  else:
   pr=cc3d.connected_components(water,connectivity=6,out_dtype=np.uint32)
   assert arrhash(pr)==r['pre_filter']
  if not Path('f3/slices/'+name+'_'+view+'.json').exists():check(m,k,view,gt,pr)
assert os.environ['CUDA_VISIBLE_DEVICES']==''
Path('f3/slices').mkdir(exist_ok=True)
for m in ['uSAM2-APG']+[a+'-'+str(s) for a in ('IB','H','PIB','ZIB') for s in (16,15,17)]:
 for k in mbdata.M:
  if Path('f3/slices/'+m+'_'+k+'_'+('native' if m=='uSAM2-APG' else 'R7-V15')+'.json').exists():continue
  while budget()['safe']<85:time.sleep(60)
  replay(m,k,mbdata.load78(k,False));gc.collect()
write('f3/slice_comparison.csv',[read(f) for f in sorted(Path('f3/slices').glob('*.json'))])
