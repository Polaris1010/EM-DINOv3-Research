"""Sparse instance linking and native-volume evaluation without a dense IoU matrix."""
from collections import Counter

import numpy as np
from scipy import sparse
from scipy.ndimage import center_of_mass
from scipy.sparse.csgraph import maximum_bipartite_matching


def counts(image):
    ids, sizes = np.unique(image[image > 0], return_counts=True)
    return dict(zip(map(int,ids),map(int,sizes)))


def intersections(a,b):
    both = (a > 0) & (b > 0)
    p = a[both].astype(np.uint64)
    q = b[both].astype(np.uint64)
    if p.max(initial=0)>0xffffffff or q.max(initial=0)>0xffffffff:
        keys,n=np.unique(np.stack((p,q),axis=1),axis=0,return_counts=True)
        return {(int(x),int(y)):int(v) for (x,y),v in zip(keys,n)}
    keys, n = np.unique((p << 32) | q, return_counts=True)
    return {(int(key) >> 32, int(key) & 0xffffffff):int(v) for key,v in zip(keys,n)}


def descriptors(ids,features):
    # Pool native spatial DINO tokens by observed ownership, with a centroid
    # fallback for instances narrower than the sampling grid.
    locations = ids[8::16,8::16]
    hh,ww = locations.shape
    embedding = features[:hh,:ww]
    labels, inverse = np.unique(locations,return_inverse=True)
    pooled = np.zeros((len(labels),features.shape[-1]),np.float32)
    np.add.at(pooled,inverse.ravel(),embedding.reshape(-1,features.shape[-1]))
    result = {int(label):val for label,val in zip(labels,pooled) if label > 0}
    missing = set(counts(ids)) - result.keys()
    if missing:
        missing = sorted(missing)
        for k,(y,x) in zip(missing, center_of_mass(ids > 0, ids, missing)):
            result[k] = features[int(y)//16,int(x)//16].copy()
    return {k:v/max(float(np.linalg.norm(v)),1e-7) for k,v in result.items()}


class Link:
    def __init__(self, iou, cosine, min_volume, min_z=2):
        self.iou,self.cosine,self.min_volume,self.min_z = iou,cosine,min_volume,min_z
        self.parent=[0]
        self.previous=None
        self.frames=[]
        self.info={}
        self.backfilled_edges=0

    def root(self,x):
        while x != self.parent[x]:
            self.parent[x]=self.parent[self.parent[x]]
            x=self.parent[x]
        return x

    def add(self,z,ids,feat):
        sizes=counts(ids)
        current={ident:i for i,ident in enumerate(sizes,len(self.parent))}
        self.parent.extend(range(len(self.parent),len(self.parent)+len(sizes)))
        self.info.update((current[key],(z,area)) for key,area in sizes.items())
        desc=descriptors(ids,feat)
        self.frames.append((z,current))
        if self.previous is not None and z == self.previous[0]+1:
            _,prev,old,old_sizes,old_desc=self.previous
            edges=[]
            for (a,b),n in intersections(prev,ids).items():
                iou=n/(old_sizes[a]+sizes[b]-n)
                cosine=float(np.dot(old_desc[a],desc[b]))
                if iou >= self.iou and cosine >= self.cosine:
                    edges.append((a,b,iou,cosine))
            # Multiple accepted fragments can have the same adjacent parent.
            # The resulting 3D ID backfills that identity on the current plane.
            self.backfilled_edges += len(edges)-min(len({a for a,_,_,_ in edges}),
                                                     len({b for _,b,_,_ in edges}))
            for a,b,_,_ in sorted(edges,key=lambda row:(-row[2],-row[3],row[0],row[1])):
                aa,bb=self.root(old[a]),self.root(current[b])
                if aa != bb:
                    self.parent[max(aa,bb)]=min(aa,bb)
        self.previous=z,ids,current,sizes,desc

    def finish(self):
        volume=Counter()
        slices={}
        for node,(z,area) in self.info.items():
            root=self.root(node)
            volume[root]+=area
            slices.setdefault(root,set()).add(z)
        keep={k:i for i,k in enumerate((k for k in sorted(volume)
                                       if volume[k]>=self.min_volume and len(slices[k])>=self.min_z),1)}
        result={}
        for z,ids in self.frames:
            lut=np.zeros(max(ids,default=0)+1,np.uint32)
            for ident,node in ids.items():
                lut[ident]=keep.get(self.root(node),0)
            result[z]=lut
        return result


class VolumeScore:
    def __init__(self):
        self.gt=Counter()
        self.pred=Counter()
        self.overlaps=Counter()
        self.semantic=np.zeros(3,dtype=np.int64)
        self.n=0

    def add(self,gt,pred,valid):
        if valid is not None:
            gt,pred=np.where(valid,gt,0),np.where(valid,pred,0)
        self.gt.update(counts(gt))
        self.pred.update(counts(pred))
        self.overlaps.update(intersections(gt,pred))
        self.semantic+=np.array([np.count_nonzero((gt>0)&(pred>0)),np.count_nonzero(gt),np.count_nonzero(pred)])
        self.n+=1

    def result(self):
        gi={key:i for i,key in enumerate(sorted(self.gt))}
        pi={key:i for i,key in enumerate(sorted(self.pred))}
        iou={(gi[g],pi[p]):n/(self.gt[g]+self.pred[p]-n) for (g,p),n in self.overlaps.items()}

        def matched(threshold):
            edges=[(g,p) for (g,p),value in iou.items() if value>=threshold]
            if not edges:
                return []
            a,b=zip(*edges)
            graph=sparse.csr_matrix((np.ones(len(a),np.uint8),(a,b)),shape=(len(gi),len(pi)))
            m=maximum_bipartite_matching(graph,perm_type="column")
            return [iou[g,p] for g,p in enumerate(m) if p>=0]

        match50,match75=matched(.5),matched(.75)
        n,m=len(gi),len(pi)
        hit,g,p=map(int,self.semantic)
        return dict(scored_planes=self.n,gt_instances=n,pred_instances=m,
                    Dice3D=2*hit/(g+p) if g+p else 1.,
                    PQ3D=2*sum(match50)/(n+m) if n+m else 1.,
                    AP50_3D=len(match50)/(n+m-len(match50)) if n+m else 1.,
                    AP75_3D=len(match75)/(n+m-len(match75)) if n+m else 1.,MAE3D=abs(n-m))
