from decode import *
from oracle import sparse,maximum_bipartite_matching
from scipy.sparse.csgraph import connected_components
A=Path(__file__).parent
def graph(y,z):
 s=VolumeScore()
 for a,b in zip(y,z):s.add(a,b,None)
 g,p,h=s.gt,s.pred,s.overlaps
 G,P=sorted(g),sorted(p)
 gi={k:i for i,k in enumerate(G)}
 pi={k:i for i,k in enumerate(P)}
 ij=[(gi[a],pi[b]) for a,b in h]
 r,c=zip(*ij) if ij else ([],[])
 u=np.array([v/(g[a]+p[b]-v) for (a,b),v in h.items()])
 mat=sparse.csr_matrix((u,(r,c)),shape=(len(g),len(p)))
 m=maximum_bipartite_matching(sparse.csr_matrix(mat>=.5),perm_type='column')
 links={G[i]:P[j] for i,j in enumerate(m) if j>=0}
 q=collect(s,'diag','internal')
 q['sum_matched_IoU']=sum(mat[i,j] for i,j in enumerate(m) if j>=0)
 q['foreground']=int(s.semantic[2])
 assert q['TP']==len(links)
 assert abs(q['PQ3D']*(len(G)+len(P))-2*q['sum_matched_IoU'])<1e-6
 q['zeroFP']=len(p.keys()-set(b for a,b in h))
 q['miss']=len(g.keys()-set(a for a,b in h))
 q['partialFP']=q['FP']-q['zeroFP']
 q['overlapFN']=q['FN']-q['miss']
 return q,s,mat,links
def components(s,mat,links):
 G,P=sorted(s.gt),sorted(s.pred)
 n=len(G);N=n+len(P)
 r,c=mat.nonzero()
 a=sparse.csr_matrix((np.ones(len(r)),(r,c+n)),shape=(N,N))
 count,lab=connected_components(a,directed=False)
 for i in range(count):
  g=np.where(lab[:n]==i)[0];p=np.where(lab[n:]==i)[0]
  t=[G[j] for j in g];b=[P[j] for j in p]
  k=sum(j in links for j in t)
  part=mat[g,:][:,p]
  score=sum(x for j,x in enumerate(part.data) if x>=.5)
  score=sum(mat[j,np.searchsorted(P,links[G[j]])] for j in g if G[j] in links)
  yield dict(gt=t,pred=b,kind=f'{min(len(t),2)}:{min(len(b),2)}',TP=k,FP=len(b)-k,FN=len(t)-k,deficit=(len(t)+len(b)-2*score)/N)

