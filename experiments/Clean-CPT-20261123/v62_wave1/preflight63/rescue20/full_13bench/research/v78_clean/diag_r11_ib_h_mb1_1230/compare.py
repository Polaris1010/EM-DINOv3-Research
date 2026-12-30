import sys,os,json,math,hashlib,time,gc,csv
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np,cc3d,scipy.ndimage as nd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
out=Path(__file__).resolve().parent
x=out.parent/'wave_r11_seed17_1229'
assert not os.getenv('CUDA_VISIBLE_DEVICES') and os.uname().nodename=='mira-4090-9'
sys.path.insert(0,str(Path.cwd()/'rescue20/full_13bench/benchmark/v78_mb1_1226c'))
import mbdata
src=(out.parent.parent/'v77_official_me2_cem/audit_d15m/r1_1226a/score.py').read_text()
exec(src[src.index('def matching('):src.index('def score(')])
code=Path('rescue20/bcd10k/decode.py').read_text()
exec(code[code.index('def drop('):code.index('def bridges(')])
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(memoryview(np.ascontiguousarray(p)).cast('B')).hexdigest()
arms=['IB-15','H-15','IB-16','H-16','IB-17','H-17']
cases='c_elegans fly_brain glycolytic_muscle hela_cell lucchi_pp salivary_gland'.split()
assert set(cases)==set(mbdata.M)
def one(m,k,gt):
 assert m in arms and k in cases
 d=out/(m+'_'+k+'.json')
 if d.is_file():return
 start=time.time()
 root=x if m.endswith('17') else out.parent/('wave_r9_1227' if m.startswith('H-') else 'wave_r10_1228')
 name=m+'_'+k
 folder=root/'external/cache'/name
 raw=read(folder/'READY')
 assert raw['model']==m and raw['case']==k
 refs={}
 for r in {root,x}:
  for j in read(r/'external/score'/(name+'.json')):
   assert (j['model'],j['case'],j['checkpoint'])==(m,k,raw['checkpoint'])
   refs[j['view']]=j
 assert set(refs)=={'V0','C2b','V15'}
 b,c,d0=[np.load(folder/f'{i}.npy',mmap_mode='r') for i in range(3)]
 assert b.shape==c.shape==d0.shape==gt.shape
 sig=[sha(t) for t in (b,c,d0)]
 if 'bcd' in raw:assert sig==raw['bcd']
 seed,n=nd.label((b>.85)&(c<.50)&(d0>.25),np.ones((3,3,3)),output=np.int32)
 drop(seed,20);seed[b<=.5]=0
 if 'marker' in refs['V0']:assert sha(seed)==refs['V0']['marker']
 water=bounded_bcd(d0,seed,b>.5) if seed.max() else np.zeros(gt.shape,np.uint32)
 del c,d0,seed
 print(m,k,'decoded',time.time()-start,flush=True)
 g=Counter();p=Counter();h=Counter();cnt=Counter();s=Counter()
 a=cc3d.connected_components(water,connectivity=6,out_dtype=np.uint32)
 if 'pre_filter' in refs['V0']:assert sha(a)==refs['V0']['pre_filter']
 N=int(a.max())+1
 # A size filter on a whole watershed ID deletes every six-connected child or none.
 # Its volume is counted before splitting, while C2b confidence is per child.
 for sl,t,y,bb in zip(a,gt,water,b):
  ids,counts=np.unique(t[t!=0],return_counts=True)
  g.update(dict(zip(ids.tolist(),counts.tolist())))
  v=sl>0
  if not v.any():continue
  pr=sl[v].astype(np.int64)
  p.update({j:int(z) for j,z in enumerate(np.bincount(pr)) if z})
  s.update({j:float(z) for j,z in enumerate(np.bincount(pr,weights=bb[v])) if z})
  ids,counts=np.unique(y[v],return_counts=True);cnt.update(dict(zip(ids.tolist(),counts.tolist())))
  ids,counts=np.unique(t[v].astype(np.int64)*N+pr,return_counts=True)
  h.update({divmod(j,N):z for j,z in zip(ids.tolist(),counts.tolist()) if j>=N})
 pre={}
 for sl,y in zip(a,water):
  ii,ix=np.unique(sl,return_index=True)
  for j,z in zip(ii.tolist(),y.ravel()[ix].tolist()):
   if j:assert pre.setdefault(j,z)==z
 del a,water
 K=math.ceil(15e6/np.prod(mbdata.sp78[k]))
 result={}
 for view in ('V0','C2b','V15'):
  ref=refs[view];assert K==ref['K']
  pp={j:n for j,n in p.items() if view=='V0' or (view=='V15' and n>=K) or (view=='C2b' and cnt[pre[j]]>=64 and (n>=K or s[j]>=.80*n))}
  hh={e:n for e,n in h.items() if e[1] in pp}
  hit=matching(g,pp,hh,50)
  gp=defaultdict(dict);pg=defaultdict(dict)
  for (i,j),n in hh.items():gp[i][j]=n;pg[j][i]=n
  tp=len(hit);used={j for j,_ in hit.values()}
  pq=2*sum(t for _,t in hit.values())/(len(g)+len(pp))
  chk=dict(GT=len(g),TP=tp,FP=len(pp)-tp,FN=len(g)-tp,PQ=pq,bgFP=len(pp)-len(pg),miss=len(g)-len(gp),merge=sum(len(i)>1 for i in pg.values()),split=sum(len(i)>1 for i in gp.values()))
  for f,z in chk.items():assert abs(z-ref[f])<1e-9,(m,k,view,f,z,ref[f])
  fp=Counter();fn={};gtstats={}
  owner={j:max(zz,key=lambda i:(zz[i],-i)) for j,zz in pg.items()}
  top=Counter(owner.values())
  for j,n in pp.items():
   if j in used:continue
   if j not in owner:fp['background']+=1;continue
   i=owner[j]
   major=pg[j][i]*2>=n
   if not major:tag='weak_overlap'
   elif i in hit:tag='satellite'
   elif top[i]>=2:tag='cofragment'
   else:tag='single'
   fp[tag]+=1
  for i,n in g.items():
   z=gp[i]
   mg=any(2*w>=n and any(jj!=i and 2*ww>=g[jj] for jj,ww in pg[j].items()) for j,w in z.items())
   sp=sum(10*w>=n for w in z.values())>=2
   tag='TP' if i in hit else 'miss' if not z else 'both' if mg and sp else 'merge' if mg else 'split' if sp else 'other'
   if tag!='TP':fn[i]=tag
   gtstats[i]=[tag,int(mg),int(sp),int(sum(z.values())*2>=n),len(z),n]
  assert sum(fp.values())==chk['FP'] and len(fn)==chk['FN']
  result[view]=dict(check=chk,fp=fp,fn=Counter(fn.values()),gt=gtstats)
 tmp=d.with_suffix('.tmp')
 tmp.write_text(json.dumps(dict(m=m,k=k,sig=sig,results=result)))
 tmp.replace(d);print('OK',m,k,round(time.time()-start),flush=True)
def run(mode):
 if mode=='small':sel=cases[:-1];mods=arms
 elif mode=='test':sel=['glycolytic_muscle'];mods=arms[:1]
 else:sel=cases[-1:];mods=arms[2*int(mode):2*int(mode)+2]
 for k in sel:
  while int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/2**20<155:time.sleep(25)
  gt=mbdata.load78(k,False)
  for m in mods:
   one(m,k,gt);gc.collect()
  del gt;gc.collect()
if __name__=='__main__':run(sys.argv[1])

