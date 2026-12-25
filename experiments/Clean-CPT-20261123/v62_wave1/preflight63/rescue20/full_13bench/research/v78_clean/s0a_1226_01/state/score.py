from audit import *
import scipy.ndimage as nd,time,resource
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from revised_sources import check
sys.path.insert(0,str(Path.cwd()/'rescue20/bcd10k'))
from decode import VolumeScore,drop,bounded_bcd
import cc3d
def matching(g,p,h,t):
 a=[(i,j,n/(g[i]+p[j]-n)) for (i,j),n in h.items() if 100*n>=t*(g[i]+p[j]-n)]
 if not a:return {}
 if t>50 or len(set(i for i,j,n in a))==len(a)==len(set(j for i,j,n in a)):return {i:(j,n) for i,j,n in a}
 ids=list(g);js=list(p)
 graph=csr_matrix(([1]*len(a),([ids.index(i) for i,j,n in a],[js.index(j) for i,j,n in a])),shape=(len(g),len(p)))
 m=maximum_bipartite_matching(graph,perm_type='column')
 return {i:(j,n) for i,j,n in a if m[ids.index(i)]==js.index(j)}
def score(ids):
 s=VolumeScore()
 for z in range(len(gt)):s.add(gt[z],ids[z],ok[z])
 g,p,h=s.gt,s.pred,s.overlaps
 hit=matching(g,p,h,50)
 tp=len(hit);n=len(g)+len(p)
 dice=2*sum(h.values())/(sum(g.values())+sum(p.values()))
 sa=[];fs=[]
 for t in range(50,96,5):
  l=len(matching(g,p,h,t))
  sa.append(l/(n-l));fs.append(2*l/n)
 u=Counter();v=Counter()
 for (i,j),cnt in h.items():u[i]+=cnt;v[j]+=cnt
 a={0:valid-sum(g.values()),**g};b={0:valid-sum(p.values()),**p}
 pairs=list((i,j,n) for (i,j),n in h.items())+[(i,0,g[i]-u[i]) for i in g]+[(0,j,p[j]-v[j]) for j in p]+[(0,0,valid-sum(g.values())-sum(p.values())+sum(h.values()))]
 vi=lambda sizes,k:sum(l*np.log2(sizes[e[k]]/l) for e in pairs if (l:=e[2])>0)/valid
 pg=Counter(j for i,j in h);gp=Counter(i for i,j in h)
 pq=2*sum(f for _,f in hit.values())/n
 return dict(Dice=dice,IoU=dice/(2-dice),PQ=pq,referencePQ=float(s.result()['PQ3D']),SQ=pq*n/(2*tp) if tp else None,RQ=2*tp/n,mSA=np.mean(sa),F150=fs[0],F175=fs[5],TP=tp,FP=len(p)-tp,FN=len(g)-tp,splitVI=vi(a,0),mergeVI=vi(b,1),miss=len(g)-len(u),bgFP=len(p)-len(v),merge=sum(q>1 for q in pg.values()),split=sum(q>1 for q in gp.values()),contactFN=len(contact-hit.keys()),isolatedFN=len(g.keys()-contact-hit.keys()),contactGT=len(contact),GT=len(g),maxShare=max(p.values(),default=0)/max(1,sum(p.values()))),hit,p,v,gp
model,key=sys.argv[1:]
assert model in models and key in V
root=O/(model+'_'+key)
assert (root/'READY').is_file()
B,C,D=[np.load(root/f'{i}.npy',mmap_mode='r') for i in range(3)]
_,g,*m=check(key)
gt=np.asarray(g.dataobj).transpose(2,1,0).copy(order='C')
ok=np.ascontiguousarray(np.asarray(m[0].dataobj).transpose(2,1,0)>0) if m else np.ones(gt.shape,bool)
gt[~ok]=0
valid=int(ok.sum());sp=np.array([float(i) for i in cases[key]['header_spacing_nm_zyx'].split('×')]);K=math.ceil(15e6/sp.prod())
rim=np.zeros_like(ok);touch=rim.copy()
for a in range(3):
 l=tuple(slice(None,-1) if i==a else slice(None) for i in range(3))
 r=tuple(slice(1,None) if i==a else slice(None) for i in range(3))
 diff=(gt[l]!=gt[r])&ok[l]&ok[r]
 rim[l]|=diff;rim[r]|=diff
 diff&=(gt[l]>0)&(gt[r]>0);touch[l]|=diff;touch[r]|=diff
contact=set(map(int,np.unique(gt[touch])))
gsize=np.bincount(gt.ravel().astype(np.int64,copy=False))
support=B>.5;bc=(B>.85)&(C<.5)
fg=gt>0
def qs(a):
 return np.percentile(a,[1,10,50,90,95,99,99.9]).tolist() if len(a) else []
info=dict(model=model,case=key,K=K,B=int(((B>.85)&ok).sum()),C=int(((C<.5)&ok).sum()),BC=int((bc&ok).sum()),BCD=int((bc&ok&(D>.25)).sum()),Dcand=qs(D[bc&ok]),binaryDice=2*int((fg&support).sum())/int(fg.sum()+(support&ok).sum()))
center=np.zeros_like(ok);pairs=[]
for i,box in enumerate(nd.find_objects(gt),1):
 if box is None:continue
 obj=gt[box]==i
 d=nd.distance_transform_edt(np.pad(obj,1))[1:-1,1:-1,1:-1]
 d[touch[box]]=0
 if d.max()<=0:continue
 mid=d>=.9*d.max();center[box]|=mid
 e=obj&rim[box]
 if e.any():pairs.append(float(D[box][mid].mean()-D[box][e].mean()))
def hist(m):
 return np.histogram(D[m],bins=4096,range=(0,1))[0][::-1].cumsum()
a=hist(center);b=hist(fg)
info.update(AP_bin=float((np.diff(a,prepend=0)*a/np.maximum(b,1)).sum()/max(a[-1],1)),positive=float(a[-1]/b[-1]),pairs=len(pairs),center_edge=float(np.median(pairs)) if pairs else None)
for n,region in [('center',center),('outer',fg&rim&~touch),('touch',touch),('inner',fg&~rim&~center),('bg',ok&~fg)]:
 info[n]=qs(D[region]);info[n+'_n']=int(region.sum())
del rim,center,touch
cc=cc3d.connected_components(support,connectivity=6)
sizes=np.bincount(cc.ravel())
info['components']=len(sizes)-1
(root/'pipeline.json').write_text(json.dumps(info))
dist=np.empty(B.shape,np.float32)
for i in range(0,len(B),12):
 j=min(i+12,len(B));h=16
 while True:
  lo=max(0,i-h);hi=min(len(B),j+h);sl=support[lo:hi]
  if sl.all() and (lo or hi<len(B)):h*=2;continue
  tmp=nd.distance_transform_edt(sl,sampling=sp)[i-lo:j-lo]
  if (not lo and hi==len(B)) or tmp.max()<h*sp[0]:
   dist[i:j]=tmp;del tmp;break
  h*=2
extra=key in ['me2-stem_val01','me2-beta_val01']
paths=['BCD','P0-EDT','P1-EDT']
if extra:
 paths+=['T10','T01','T11','skip','0.10','0.15','0.20','0.30']
 mx=np.zeros(len(sizes),np.float32)
 for z in range(len(cc)):np.maximum.at(mx,cc[z],dist[z])
for path in paths:
 dst=root/(path+'.json')
 if dst.exists():continue
 t=time.time()
 mask=bc.copy()
 if path=='P0-EDT':mask=B>.85
 elif path in ['T10','T11']:mask&=dist>.25*mx[cc]
 elif path not in ['P1-EDT','skip']:mask&=D>(.25 if path in ['BCD','T01'] else float(path))
 seeds,n=nd.label(mask,np.ones((3,3,3)),output=np.int32)
 del mask
 drop(seeds,20)
 zcc=sizes.copy();zcc[0]=0
 zcc[np.unique(cc[seeds>0])]=0
 q=seeds[(gt>0)&(seeds>0)]
 combos=np.unique(q.astype('i8')*len(gsize)+gt[(gt>0)&(seeds>0)])
 shared=Counter(combos//len(gsize))
 stages=dict(raw=int(n),after=int(seeds.max()) if n==0 else int(np.count_nonzero(np.bincount(seeds.ravel())[1:])),shared=sum(x>1 for x in shared.values()),solo=sum(x==1 for x in shared.values()),unseeded=int((zcc>0).sum()),lostvox=int(zcc.sum()))
 terrain=dist if path in ['P0-EDT','P1-EDT','T01','T11'] else D
 pred=cc3d.connected_components(bounded_bcd(terrain,seeds,support),connectivity=6,out_dtype=np.uint32) if stages['after'] else np.zeros(gt.shape,np.uint32)
 del seeds
 sz=np.bincount(pred.ravel());stages.update(before=int(len(sz)-1),deleted=int((sz[1:]<K).sum()))
 result=[]
 for vol in ('V0','V15'):
  if vol=='V15':drop(pred,K)
  stats,hit,p,v,gp=score(pred)
  if vol=='V0':
   stages.update(deletedTP=sum(sz[j]<K for j,_ in hit.values()),deletedBG=sum(sz[j]<K and not v[j] for j in p))
  fps=Counter()
  for j in p.keys()-{j for j,_ in hit.values()}:fps[int(np.searchsorted([75e5,15e6,30e6],sp.prod()*p[j],side='right'))]+=1
  stats.update({f'FPbin{i}':fps[i] for i in range(4)})
  if path in paths[:3]:
   with open(root/f'{path}_{vol}.csv','w') as file:
    writer=csv.writer(file);writer.writerow(['id','contact','nm3','matched','fragments'])
    for i in np.nonzero(gsize)[0]:
     if i:writer.writerow([i,int(i in contact),gsize[i]*sp.prod(),int(i in hit),gp[i]])
  result.append(dict(model=model,case=key,path=path,volume=vol,**stats,**stages,elapsed=time.time()-t,peakGiB=resource.getrusage(0).ru_maxrss/2**20))
 del pred
 tmp=dst.with_suffix('.part');tmp.write_text(json.dumps(result,default=lambda a:a.item(),allow_nan=False));tmp.replace(dst)
 print(model,key,path,[i['PQ'] for i in result],flush=True)
(root/'SCORED').touch()

