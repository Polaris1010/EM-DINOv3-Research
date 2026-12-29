from interfaces_cpu import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
src=(W.parents[2]/'v77_official_me2_cem/audit_d15m/r1_1226a/score.py').read_text()
exec(src[src.index('def matching'):src.index('def score')])
src=(Path(os.environ['dec']).parent/'labels.py').read_text()
exec(src[src.index('def outline'):src.index('def case(')])
def edges(g,q):
 cnt=Counter()
 for x,y in zip(g,q):
  m=(x>0)&(y>0)
  a,h=np.unique((x[m].astype('int64')<<32)+y[m],return_counts=True)
  cnt.update(dict(zip(a.tolist(),h.tolist())))
 return {(q>>32,q&4294967295):v for q,v in cnt.items()}
def one(c):
 g,ok=gt(c)
 if ok is None:ok=np.ones_like(g,bool)
 b,C,Dp=probs('H-16',c);fg=b>.5
 out=np.empty_like(g,dtype='i2'); build(g,ok,out)
 ct=(out&8192)>0
 dg=(out&4095).astype('f')/4095
 del out
 _,touch=outline(g,ok)
 s,_,_,_,_,n=load('H-16',c,'V0');rows=[]
 for mode in ['O00','O10_contact','O10_outer','O10_all','O01','O11']:
  f=W/(c+'.'+mode+'.csv')
  if f.exists():continue
  d=dg if mode in ('O01','O11') else Dp
  passing=C<.50
  if mode=='O10_contact':passing[touch]=False
  if mode=='O10_outer':passing[ct&~touch]=False
  if mode in ('O10_all','O11'):passing[ok]=~ct[ok]
  seeds,_=nd.label((b>.85)&passing&(d>.25),np.ones((3,3,3)),output=np.int32)
  del passing
  drop(seeds,20);seeds[~fg]=0
  h=edges(g,seeds);count=Counter(j for i,j in h)
  shared=len({i for i,j in h if count[j]>1})/len(n)
  pred=cc3d.connected_components(bounded_bcd(d,seeds,fg),connectivity=6,out_dtype=np.uint32)
  del seeds
  big=np.bincount(pred.ravel());pred[~ok]=0
  z=np.bincount(pred.ravel());h=edges(g,pred)
  del pred
  rows=[]
  for v in ['V0','V15']:
   p={j:int(jj) for j,jj in enumerate(z) if j and jj and (v=='V0' or big[j]>=s['K'])}
   overlaps={(i,j):l for (i,j),l in h.items() if j in p}
   hit=matching(n,p,overlaps,50)
   pq=2*sum(a for j,a in hit.values())/(len(n)+len(p))
   merge=sum(t>1 for t in Counter(j for i,j in overlaps).values())
   split=sum(t>1 for t in Counter(i for i,j in overlaps).values())
   if mode=='O00':
    old=load('H-16',c,v)[0]
    assert abs(pq-old['PQ'])<1e-8 and abs(shared-old['shared'])<1e-8 and merge==old['merge'] and split==old['split'],(c,v,pq,shared,merge,split,old)
   rows.append(dict(case=c,mode=mode,view=v,PQ=pq,shared=shared,merge=merge,split=split,TP=len(hit),FP=len(p)-len(hit),FN=len(n)-len(hit)))
  save(f.name,rows);print(c,mode,time.ctime())
def run(c):
 try:one(c)
 except:traceback.print_exc()
if __name__=='__main__':
 with ProcessPoolExecutor(11) as pool:list(pool.map(run,V))

