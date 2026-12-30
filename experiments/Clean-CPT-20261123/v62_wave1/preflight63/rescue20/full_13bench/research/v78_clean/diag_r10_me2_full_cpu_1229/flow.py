import os,sys,time,json,csv,math,hashlib,ast,io,zipfile,itertools,resource,traceback,subprocess,fcntl,inspect
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np,nibabel as nib,cc3d,scipy,skimage
import scipy.ndimage as nd
from skimage.morphology import ball,remove_small_objects
from skimage.measure import label
from skimage.segmentation import watershed
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.uname().nodename in ['mira-4090-7','mira-4090-9']
host=os.uname().nodename
X=Path(__file__).resolve().parent
P=X.parent/'diag_r10_postproc_mitoem2_1229'
S=X.parent/'diag_r10_postproc_seal_1229'
B=Path('rescue20/bcd10k').resolve()
O=Path(os.environ['o'])
U=Path(os.environ['a'])
dat=Path(os.environ['f'])/'v76/ME2_official_dev_23_11/v24576012'
sys.path.insert(0,str(B))
from decode import VolumeScore,bounded_bcd
exec('from scipy.sparse import csr_matrix\nfrom scipy.sparse.csgraph import maximum_bipartite_matching')
src=(O/'score.py').read_text()
exec(src[src.index('def matching'):src.index('def score(')])
def rate(x,y):return x/y if y else None
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for v in iter(lambda:f.read(4194304),b''):h.update(v)
 return h.hexdigest()
def dump(p,r):
 t=p.with_suffix('.tmp'+str(os.getpid()))
 t.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
 t.replace(p)
def rows(p):return list(csv.DictReader(p.open()))
def table(p,data):
 t=p.with_suffix('.tmp'+str(os.getpid()))
 with t.open('w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in data for k in r)))
  w.writeheader();w.writerows(data)
 t.replace(p)
V=sorted(['me2-'+i+'_val01' for i in 'beta jurkat macro mossy podo sperm stem'.split()]+['me2-pyra_val0'+str(j) for j in range(1,5)])
A='H HM IB PIB ZIB'.split()
models=[a+'-'+j for a in A for j in ('15','16')]
paths='M64 M500 MR500 D64 D500 DR500'.split()
assert sha(P/'SHA256SUMS')==read(P/'ALL_DONE')['sha']==read(S/'ALL_DONE')['prev']
assert sha(S/'SHA256SUMS')==read(S/'ALL_DONE')['sha']
assert rows(P/'inputs.csv')==rows(P/'original_8/inputs.csv')
man={}
for n,ms in [('inputs',models[:8]),('inputs_zib',models[8:])]:
 for t in rows(P/(n+'.csv')):
  m,k=t['model'],t['case']
  root=Path(os.environ['e' if m=='H-15' else 'b' if m.split('-')[0] in ['H','HM'] else 'w'])
  assert m in ms and k in V and (m,k) not in man and Path(t['cache'])==root/'cache'/(m+'_'+k)
  man[m,k]=t
assert set(man)==set(itertools.product(models,V))
seal={(t['model'],t['case']):t for t in rows(S/'anchors.csv')}
with zipfile.ZipFile(dat/'metadata.zip') as z:
 meta={r['case_id']:r for r in csv.DictReader(io.StringIO(z.read('case_manifest.csv').decode('utf-8-sig'))) if r['case_id'] in V and r['split']=='val'}
assert sorted(meta)==V
src=(P/'run.py').read_text()
exec(src[src.index('def stamp'):src.index('def one(q)')])
src=(U/'metrics2.py').read_text()
exec(src[src.index('def overlaps'):src.index('def relations')])
def drop(a,k):
 v=gsize(a);keep=v>=k;keep[0]=True
 for sl in a:sl[~keep[sl]]=0
 return int(((v>0)&~keep).sum())
def final500(a):
 # ID ordering: original label, then first raster voxel of component
 c=cc(a);v=gsize(c)
 ids=np.flatnonzero(v>=500);ids=ids[ids>0]
 par=np.zeros(len(v),np.uint32)
 for z,s in enumerate(c):
  nz=s!=0;par[s[nz]]=a[z][nz]
 ids=ids[np.argsort(par[ids],kind='stable')]
 lut=np.zeros(len(v),np.uint32);lut[ids]=np.arange(1,len(ids)+1)
 for sl in c:sl[:]=lut[sl]
 return c,len(v)-1-len(ids)
def dil(a):
 fp=ball(1);b=nd.grey_dilation(a,footprint=fp)
 n=0
 for i in range(0,len(a),12):
  l=max(0,i-1);r=min(len(a),i+13)
  t=a[l:r].copy();t[t==0]=2**32-1
  mn=nd.grey_erosion(t,footprint=fp)[i-l:i-l+12]
  n+=np.count_nonzero(b[i:i+12]>mn)
 return b,n
def edt(a):
 # Exact EDT on tiles. Increase halo if an excluded site could be nearer.
 res=np.zeros(a.shape,np.float64)
 for xyz in itertools.product(*(range(0,n,96) for n in a.shape)):
  end=tuple(min(x+96,n) for x,n in zip(xyz,a.shape))
  tile=tuple(map(slice,xyz,end))
  if not a[tile].any():continue
  h=10
  while True:
   start=tuple(max(0,x-h) for x in xyz)
   sl=tuple(slice(l,b+h) for l,b in zip(start,end))
   t=tuple(slice(x-l,b-l) for x,l,b in zip(xyz,start,end))
   roi=a[sl]
   if roi.all() and roi.shape!=a.shape:h*=2;continue
   d=nd.distance_transform_edt(roi)[t]
   if d.max()<=h+1 or roi.shape==a.shape:
    res[tile]=d;break
   h=max(2*h,int(math.ceil(d.max())))
 return res
def tests():
 for n in [20,50,64,500]:
  t=np.zeros((1,1,2*n-1),np.int32)
  t[:,:,:n-1]=77;t[:,:,n-1:]=2
  a=t.copy();assert drop(a,n)==1 and (a==2).sum()==n
  assert np.array_equal(a,remove_small_objects(t,n))
 y=np.zeros((5,10,40),np.uint32);y[:,:,:10]=9;y[:,:,10:20]=7;y[:,:,21:31]=9;y[:,:,32:]=3
 out,removed=final500(y)
 assert removed==1 and np.all(out[:,:,:10]==2) and np.all(out[:,:,10:20]==1) and np.all(out[:,:,21:31]==3)
 a=np.zeros((2,2,2),np.int32);a[0,0,0]=a[1,1,1]=1
 assert cc(a).max()==2 and label(a>0).max()==1
 b=np.array([[[1,0,2]]],np.uint32);c,n=dil(b);e,_=dil(b[:,:,::-1].copy())
 assert n==1 and c[0,0,1]==e[0,0,1]==2
 rng=np.random.default_rng(11)
 mask=rng.random((48,103,99))>.8;mask[5:39,62:,50:]=True
 v=edt(mask);assert np.array_equal(v,nd.distance_transform_edt(mask))
 for z in [np.zeros_like(mask),mask]:
  for u in [v,rng.integers(1,8,z.shape).astype('f')]:
   seed=z&(rng.random(z.shape)>.93)
   a=label(seed);b=nd.label(seed,np.ones((3,3,3)),output=np.int32)[0]
   assert np.array_equal(a,b)
   assert np.array_equal(watershed(-u.astype(float),a,mask=z),bounded_bcd(u,b,z))
 assert not final500(np.zeros_like(y))[0].any()
 return dict(thresholds=[20,50,64,500],swap_ID_changes_owner=True,edt=True,cc=True,empty=True,WS=True)
def count(g,keep):
 p={j:n for j,n in g.pred.items() if keep[j]}
 h={(i,j):n for (i,j),n in g.overlaps.items() if keep[j]}
 return sorted(matching(g.gt,p,h,50))
def peak():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
def check(q,h):
 return [f for f in 'PQ mSA Dice small TP FP FN GT bgFP merge split shared smallTP smallN seedN'.split() if q[f]!=h[f]]
def arm(tag,b,c,d,m,k,prior):
 start=time.time();bc=tag=='M';fg=b>(.60 if bc else .50)
 test=((b>.95)&(c<.5)) if bc else ((b>.85)&(c<.5)&(d>.25))
 markers,n=nd.label(test,np.ones((3,3,3)),output=np.int32)
 if bc and m=='IB-16' and k in trial:assert np.array_equal(label(test),markers)
 del test
 a=dict(raw_seedN=n,drop20=drop(markers,20),fg_vox=int(fg.sum()))
 markers[~fg]=0;sm=seedinfo(markers)
 a['hash_marker']=stamp(markers)
 if not bc:assert a['hash_marker']==seal[m,k]['marker_sha']
 w=bounded_bcd(b if bc else d,markers,fg)
 del markers
 a['pre64']=int(np.count_nonzero(gsize(w)[1:]))
 if not bc:
  orig=cc(w)
  g=graph(orig);v=gsize(orig)
  a['V0_hash']=stamp(orig)
  for key,cut in [('V0',1),('V15',K)]:
   assert not check(stats(g,v>=cut,key,*sm),prior[key])
  del orig,g,v
 a['drop64']=drop(w,64);p=cc(w);del w
 v=gsize(p);a['postCC']=len(v)-1
 a['hash64']=stamp(p)
 if not bc:
  assert a['hash64']==seal[m,k]['B1_pred_sha']
  a['V0_partition_same']=a['V0_hash']==a['hash64']
 g=graph(p);out=[]
 def score1(name,g,keep,**kw):
  r=stats(g,keep,name,*sm)
  ids=count(g,keep);assert len(ids)==r['TP']
  r.update(IDs=ids,RQ=2*r['TP']/(2*r['TP']+r['FP']+r['FN']),Recall=r['TP']/r['GT'],otherFP=r['FP']-r['bgFP'],valid_candidates=r['TP']+r['FP'],seconds=time.time()-start,peak_GiB=peak(),**kw)
  r['SQ']=r['PQ']/r['RQ'] if r['TP'] else None
  out.append(r)
 score1(tag+'64',g,v>0,candidates=len(v)-1)
 a['anchor']='B2' if bc else 'B1'
 a['delta']=check(out[0],prior[a['anchor']])
 assert not a['delta'],a
 # already 6-connected. Removing IDs and monotone compacting leaves the score graph equivalent
 a['F500_drop']=int(np.count_nonzero(v[1:]<500))
 score1(tag+'500',g,v>=500,candidates=len(v)-1-a['F500_drop'])
 if m=='IB-16' and k in trial:
  f,rm=final500(p);h=graph(f)
  assert rm==a['F500_drop'] and not check(stats(h,gsize(f)>0,'f',*sm),out[-1])
  del f,h
 print('64/500',m,k,tag,round(time.time()-start),peak(),flush=True)
 del g
 a['drop50']=drop(p,50)
 z,a['conflicts']=dil(p);del p
 a['outside']=sum(int(np.count_nonzero(i[~j])) for i,j in zip(z,fg))
 z[~fg]=0
 shared,ns=seedinfo(z)
 a['R_marker']=stamp(z)
 startd=time.time();dist=edt(fg);a['edt_s']=time.time()-startd
 print('EDT',m,k,tag,round(a['edt_s']),flush=True)
 t=bounded_bcd(dist,z,fg)
 del dist,z,fg
 a['drop500_R']=drop(t,500)
 f,a['drop500_RF']=final500(t);del t
 a['hash_R']=stamp(f)
 score1(tag+'R500',graph(f),gsize(f)>0,candidates=int(f.max()),R_shared=shared,R_seedN=ns)
 return dict(stages=a,scores=out)
trial=['me2-'+n+'_val01' for n in ['jurkat','beta','mossy','stem']]
def io_now():
 return {l.split(':')[0]:int(l.split(':')[1]) for l in Path('/proc/self/io').read_text().splitlines() if l.split(':')[0] in ['read_bytes','write_bytes','rchar']}
def run(m,k):
 global gt,ok,K,total
 t=man[m,k];p=Path(t['cache']);key=m+'_'+k
 dst=X/'rows'/(key+'.json')
 if dst.exists():return
 lock=X/'locks'/key
 try:lock.mkdir()
 except FileExistsError:return
 start=time.time();io0=io_now()
 print('START',key,time.ctime(),os.getpid(),host)
 q=read(P/'rows'/(key+'.json'));assert (q['model'],q['case'])==(m,k) and q['anchor']
 prior={a['variant']:a for a in q['rows']}
 b,c,d=[np.load(p/f'{i}.npy',mmap_mode='r') for i in range(3)]
 assert [stamp(a) for a in (b,c,d)]==ast.literal_eval(t['BCD_sha'])
 lim=[(float(v.min()),float(v.max())) for v in (b,c,d)]
 assert all(0<=a<=y<=1 for a,y in lim),lim
 r=meta[k]
 def vol(n):return np.ascontiguousarray(np.asarray(nib.load(dat/Path(r[n]).name).dataobj).T)
 gt=vol('instances')
 ok=vol('mask')>0 if r['mask'] else np.ones(gt.shape,bool)
 assert gt.shape==b.shape==c.shape==d.shape==ok.shape==tuple(int(r[j]) for j in 'zyx')
 sp=np.array(r['header_spacing_nm_zyx'].split('×'),float)
 assert np.array_equal(sp,ast.literal_eval(t['spacing']))
 K=math.ceil(15e6/sp.prod());total=prior['V0']['GT']
 core=dict(model=m,case=k,host=host,pid=os.getpid(),start=start,grid=b.shape,bcd_sha=t['BCD_sha'],ranges=lim,spacing=sp,K=K,valid=stamp(ok),GThash=stamp(gt))
 for tag in 'DM':core[tag]=arm(tag,b,c,d,m,k,prior)
 g=graph(np.zeros(gt.shape,np.uint8))
 assert len(g.gt)==total
 core.update(ids=sorted(g.gt),smallIDs=sorted(i for i,n in g.gt.items() if n<K),seconds=time.time()-start,peak=peak(),io={n:q-io0[n] for n,q in io_now().items()},code=sha(Path(__file__)))
 dump(dst,core);print('DONE',key,round(core['seconds']),peak(),time.ctime())
def preflight():
 checks=tests()
 supp={(t['model'],t['case']) for t in rows(P/'supplement/track_b_mitoem2_postproc.csv') if t['level']=='case'}
 assert supp==set(man)==set(seal)
 for (m,k),t in man.items():
  p=Path(t['cache']);r=read(p/'ready')
  assert r['case']==k and r['model']==m and r['variant']=='unit' and r['sha']==ast.literal_eval(t['BCD_sha'])
  assert all((p/(str(j)+'.npy')).is_file() for j in range(3))
 import importlib.metadata as im
 files=[*sorted((X/'reference').glob('*.py')),P/'run.py',S/'prepare.py',B/'decode.py',Path(inspect.getfile(VolumeScore)),O/'score.py',U/'infer.py',U/'metrics2.py',P/'inputs.csv',P/'inputs_zib.csv',Path(__file__)]
 dump(X/'audit/source_versions.json',dict(code={str(p):sha(p) for p in files},version={j:im.version(j) for j in ['numpy','scipy','scikit-image','connected-components-3d','nibabel']},tests=checks,original=88,supplement=22,inputs=len(man),commit='75975e889b69a058b66c4fedd33e38c42d9d0b5d',host=host))
 print('PRECHECK',len(man),checks)
if __name__=='__main__':
 if sys.argv[1]=='trial':
  preflight()
  run('IB-16',trial[0])
 else:run(sys.argv[1],sys.argv[2])
