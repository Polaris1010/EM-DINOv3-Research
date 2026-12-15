"""CPU only. Each fragment is identified by (z, local ID). No dense 3D relabel."""
from collections import Counter,defaultdict
from math import log2
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'context_and_3d_pp_20261203'))
from topology import VolumeScore,intersections,counts,maximum_bipartite_matching,sparse

def metrics(s):
    out=s.result()
    g,p,h=s.gt,s.pred,s.overlaps
    # Include missed/extra foreground using label 0, exclude joint background.
    x=Counter(h)
    ga,pa=Counter(),Counter()
    for (i,j),n in h.items():ga[i]+=n;pa[j]+=n
    for i,n in g.items():
        if n>ga[i]:x[i,0]=n-ga[i]
    for j,n in p.items():
        if n>pa[j]:x[0,j]=n-pa[j]
    total=sum(x.values())
    for axis,tag in enumerate(('split','merge')):
        marginal=Counter()
        for pair,n in x.items():marginal[pair[axis]]+=n
        out['VI_'+tag]=sum(n*log2(marginal[pair[axis]]/n) for pair,n in x.items())/max(1,total)
        deg=Counter(pair[axis] for pair in h)
        out['False_'+tag.title()+'_Rate']=sum(v>1 for v in deg.values())/max(1,len((g,p)[axis]))
    # Same global matching as VolumeScore. Matched pairs and FN use GT volume, FP predicted volume.
    gi={k:i for i,k in enumerate(sorted(g))};pi={k:i for i,k in enumerate(sorted(p))}
    ious={(i,j):n/(g[i]+p[j]-n) for (i,j),n in h.items() if 3*n>=g[i]+p[j]}
    matches={}
    if ious:
        a,b=zip(*[(gi[i],pi[j]) for i,j in ious])
        mat=sparse.csr_matrix((np.ones(len(a),np.uint8),(a,b)),shape=(len(g),len(p)))
        js=sorted(p)
        matches={i:js[j] for i,j in zip(sorted(g),maximum_bipartite_matching(mat,perm_type='column')) if j>=0}
    fp=p.keys()-set(matches.values())
    for lo,hi in ((0,1000),(1000,10000),(10000,100000),(100000,float('inf'))):
        ids=[i for i in g if lo<=g[i]<hi]
        n=len(ids)+sum(i in matches for i in ids)+sum(lo<=p[j]<hi for j in fp)
        out[f'PQ3D_{lo}_{hi}']=2*sum(ious[i,matches[i]] for i in ids if i in matches)/n if n else None
    return out

class Fragments:
    def __init__(self):
        self.g=Counter(); self.p=Counter(); self.hit=Counter(); self.vote={}; self.n=0
        self.areas={};self.graph=[];self.prev=None
    def add(self,z,ids,gt,valid=None,rag=()):
        # rag contains (id_a,id_b,accepted) for eligible edges from wave_b_eval.interfaces.
        assert ids.shape==gt.shape
        sizes=counts(ids)
        self.areas.update({(z,k):n for k,n in sizes.items()})
        self.graph.extend(((z,a),(z,b),bool(ok),'xy') for a,b,ok in rag)
        if self.prev is not None and self.prev[0]==z-1:
            _,last=self.prev
            for a,b in intersections(last,ids):
                self.graph.append(((z-1,a),(z,b),False,'z'))
        self.prev=z,ids
        if valid is not None:ids,gt=np.where(valid,ids,0),np.where(valid,gt,0)
        self.n+=1
        self.g.update(counts(gt));self.p.update({(z,k):n for k,n in counts(ids).items()})
        votes=defaultdict(list)
        for (i,k),n in intersections(gt,ids).items():
            self.hit[i,(z,k)]=n;votes[k].append((n,-i))
        for k in sizes:self.vote[z,k]=-max(votes[k])[1] if votes[k] else None
    def score(self,mapping):
        s=VolumeScore();s.n=self.n;s.gt=self.g
        for k,n in self.p.items():
            if mapping[k]:s.pred[mapping[k]]+=n
        for (i,k),n in self.hit.items():
            if mapping[k]:s.overlaps[i,mapping[k]]+=n
        s.semantic[:]=sum(s.overlaps.values()),sum(self.g.values()),sum(s.pred.values())
        return metrics(s)
    def e1(self):
        # Keep false positives separate, never erase a fragment.
        return self.score({k:v or -i for i,(k,v) in enumerate(self.vote.items(),1)})
    def e2(self,mode='both',min_size=128,min_z=2):
        # For one-sided ablations supply actual accepted link decisions in graph.
        assert mode in ('both','veto','recover','replay')
        parent={k:k for k in self.vote}
        def root(a):
            while parent[a]!=a:
                parent[a]=parent[parent[a]];a=parent[a]
            return a
        for a,b,ok,axis in self.graph:
            same=self.vote[a] is not None and self.vote[a]==self.vote[b]
            if {'both':same,'veto':ok and same,'recover':ok or same,'replay':ok}[mode]:
                x,y=root(a),root(b);parent[max(x,y)]=min(x,y)
        sizes=Counter();zs=defaultdict(set)
        for k,n in self.areas.items():
            r=root(k);sizes[r]+=n;zs[r].add(k[0])
        keep={r:i for i,r in enumerate(sizes,1) if sizes[r]>=min_size and len(zs[r])>=min_z}
        return self.score({k:keep.get(root(k),0) for k in self.vote})

if __name__=='__main__':
    g=np.array([[1,1,1,1,0,2,2]],np.uint32)
    p=np.array([[1,1,2,2,0,3,3]],np.uint32)
    s=VolumeScore();s.add(g,p,None)
    a=metrics(s);assert a['False_Split_Rate']==.5 and a['VI_merge']==0 and abs(a['VI_split']-4/6)<1e-8
    s=VolumeScore();s.add(p,g,None)
    assert metrics(s)['False_Merge_Rate']==.5
    f=Fragments()
    for z in range(2):f.add(z,p,g,rag=[(1,2,False),(2,3,True)])
    assert f.e1()['PQ3D']==f.e2(min_size=1)['PQ3D']==1
    assert f.e2('recover',1)['PQ3D']<1
    f=Fragments();f.add(0,np.array([[1,2,3]]),np.array([[1,0,2]]),np.array([[True,True,False]]))
    assert f.e1()['pred_instances']==2 and f.e1()['Dice3D']==2/3
    print('PASS split/merge, VI, E1 foreground conservation, E2, masked FP')
