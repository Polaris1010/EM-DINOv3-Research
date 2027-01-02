from pre import *
from collections import Counter,defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy import ndimage as nd
import cc3d
from skimage.segmentation import watershed
src=(B.parent/'v77_official_me2_cem/audit_d15m/r1_1226a/score.py').read_text()
exec(src[src.index('def matching('):src.index('def score(')])
def stat(g,p,h,K=None):
 hit=matching(g,p,h,50); n=len(p)+len(g);tp=len(hit);fn=g.keys()-hit.keys()
 pp={j for j,_ in hit.values()};other=set(p)-pp
 if not n:raise ValueError('double empty')
 t=sum(h.values());u=sum(g.values())+sum(p.values());pqsum=sum(f for _,f in hit.values())
 z=dict(PQ=2*pqsum/n,mSA=0.,Dice=2*t/u,IoU=t/(u-t),matched_iou=pqsum,SQ=pqsum/tp if tp else None,RQ=2*tp/n,Recall=tp/len(g) if g else None,TP=tp,FP=len(p)-tp,FN=len(fn),GT=len(g),pred=len(p))
 for th in range(50,96,5):
  val=len(matching(g,p,h,th))
  z['SA'+str(th)]=val/(n-val)
  if th in (50,75):z['F1_'+str(th)]=2*val/n
 z['mSA']=float(np.mean([z['SA'+str(th)] for th in range(50,96,5)]))
 peaks={};gtp=Counter();prg=defaultdict(set);frag=Counter()
 for (i,j),v in h.items():
  gtp[i]+=1;peaks[j]=max(peaks.get(j,(0,0)),(v,-i))
  if v*10>=g[i]:frag[i]+=1
  if v*2>=g[i]:prg[j].add(i)
 split={i for i in frag if frag[i]>=2};merge=set().union(*(s for s in prg.values() if len(s)>1))
 ofp=other&peaks.keys()
 z.update(bgFP=len(other)-len(ofp),overlapping_FP=len(ofp),split_count=len(split),split_FN=len(split&fn),merge_FN=len(merge&fn),mixed_FN=len(split&merge&fn),split_rate=len(split)/len(g) if g else None,fragment_FP=sum(gtp[-peaks[j][1]]>1 for j in ofp))
 if K:
  small={i for i in g if g[i]<K};sp={i for i in p if p[i]<K}
  z.update(K=K,smallN=len(small),smallTP=len(small&hit.keys()),small_pred=len(sp),small_predTP=len(sp&pp),small_recall=len(small&hit.keys())/len(small) if small else None)
 return z,dict(g=list(g.items()),p=list(p.items()),h=[[i,j,v] for (i,j),v in h.items()],hit=hit,split=sorted(split),merge=sorted(merge))
def acc(gt,pr,mask):
 g=Counter();p=Counter();h=Counter()
 for i in range(len(gt)):
  a=gt[i];b=pr[i]
  if mask is not None:a=a[mask[i]];b=b[mask[i]]
  assert min(a.min(initial=0),b.min(initial=0))>=0
  for x,c in [(a,g),(b,p)]:
   j,k=np.unique(x[x>0],return_counts=True);c.update(dict(zip(j.tolist(),k.tolist())))
  sel=(a>0)&(b>0)
  v=(a[sel].astype('uint64')<<32)|b[sel].astype('uint64')
  ids,cc=np.unique(v,return_counts=True)
  for j,k in zip(ids.tolist(),cc.tolist()):h[j>>32,j&4294967295]+=k
 return g,p,h
def solve2(x):
 b,c,d=x
 q,n=nd.label((b>.85)&(c<.50)&(d>.25),np.ones((3,3)),output=np.int32)
 q[np.bincount(q.ravel())[q]<20]=0
 mark=q>0
 for rule in ['R0-2D-V0','R7-2D-V0']:
  if rule.startswith('R7'):
   u,_=nd.label(mark|((b>.90)&(c<.20)&(d>.20)),np.ones((3,3)),output=np.int32)
   q=np.where(mark,u,0)
  assert np.array_equal(q>0,mark)
  a=watershed(-d.astype('f8'),q,mask=b>.50)
  yield rule,cc3d.connected_components(a,connectivity=4,out_dtype=np.uint32)
