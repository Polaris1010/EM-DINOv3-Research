import json,sys,os,math,pickle,csv,statistics,itertools
from pathlib import Path
import numpy as np,zarr
from collections import Counter
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.segmentation import watershed
from concurrent.futures import ProcessPoolExecutor
D=Path.cwd().parent
B=D.parents[2]
pre=D/'bc_full2/nnUNet_preprocessed/Dataset962_BCFull'
sys.path.insert(0,str(D.parent/'routeA_3dflow_20261215'))
from oracle import VolumeScore
root=Path('rescue20')
work=root/'mve_three_tracks'
grid=[0,2000000,5000000,9000000,15000000,20000000,30000000,50000000]
split=json.loads((pre/'splits_final.json').read_text())[0]
paths=json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())
def truth(k):
    assert k in split['train']+split['val']
    row=next(x for x in paths if x['volume_id']==k)
    g=zarr.open_group(str(B.parent/'MitoVerse_data'/row['zarr']),mode='r')
    sp=list(g.attrs.asdict()['mitoverse']['voxel_nm'])[::-1]
    assert sp==row['spacing_zyx_nm'] and min(sp)>0
    return g['mito'],float(np.prod(sp))
def quant(k):
    g,v=truth(k);cnt=Counter()
    for i in range(0,g.shape[0],16):
        a,b=np.unique(g[i:i+16],return_counts=True);cnt.update(dict(zip(map(int,a),map(int,b))))
    vals=np.array([n*v for j,n in cnt.items() if j>0])
    return dict(volume=k,instances=len(vals),p1=np.percentile(vals,1),p5=np.percentile(vals,5))
def write(path,rows):
    with path.open('x') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def collect(score,out):
    from oracle import sparse,maximum_bipartite_matching
    import numpy as np
    m=score.result()
    g,p,h=score.gt,score.pred,score.overlaps
    gi={v:i for i,v in enumerate(sorted(g))}
    pi={v:i for i,v in enumerate(sorted(p))}
    pairs=[(gi[i],pi[j]) for (i,j),n in h.items() if 3*n>=g[i]+p[j]]
    hit=set()
    if pairs:
        rows,cols=zip(*pairs)
        graph=sparse.csr_matrix((np.ones(len(rows),np.uint8),(rows,cols)),shape=(len(g),len(p)))
        keys=sorted(p)
        hit={keys[int(j)] for j in maximum_bipartite_matching(graph,perm_type="column") if j>=0}
    tp=len(hit)
    rq=2*tp/(len(g)+len(p)) if g or p else 1.
    sq=m['PQ3D']/rq if rq else 0.
    def mult(axis):return sum(n>=2 for n in Counter(pair[axis] for pair in h).values())
    row=dict(model=name,volume=key,Dice3D=m['Dice3D'],PQ3D=m['PQ3D'],SQ=sq,RQ=rq,TP=tp,FP=len(p)-tp,FN=len(g)-tp,
             Merge=mult(1),Split=mult(0),FP_lt1000=sum(p[k]<1000 for k in p.keys()-hit),FP_lt128=sum(p[k]<128 for k in p.keys()-hit))
    for t in ['50','75']:
        ap=m['AP'+t+'_3D']
        row['AP'+t]=ap;row['F1_'+t]=2*ap/(1+ap)
    return row


def scan(s,cnts,v):
    for vol in grid:
        keep={j for j in s.pred if cnts[j]>=math.ceil(vol/v)}
        h=VolumeScore();h.gt=s.gt;h.n=s.n
        h.pred=Counter({j:s.pred[j] for j in keep})
        h.overlaps=Counter({(i,j):n for (i,j),n in s.overlaps.items() if j in keep})
        h.semantic=np.array([sum(h.overlaps.values()),sum(h.gt.values()),sum(h.pred.values())])
        yield dict(collect(h,None),nm3=vol)
def task(args):
    global name,key
    name,key=args
    path=work/(name+'_'+key+'.csv')
    if path.exists():return list(csv.DictReader(path.open()))
    gt,v=truth(key)
    dest=root/'post21'/(name+'_'+key)
    p,b=[np.load(dest/(n+'.npy'),mmap_mode='r') for n in ['fg','edge']]
    result=[]
    for fg,t in itertools.product([.6,.55,.65],[.95,.90,.975]):
        seeds=label((p>t)&(b<.5));sizes=np.bincount(seeds.ravel());seeds[sizes[seeds]<20]=0
        ids=watershed(-p.astype(np.float64),seeds,mask=p>fg);del seeds
        counts=np.bincount(ids.ravel());ids[counts[ids]<64]=0;ids=label(ids,connectivity=1)
        s=VolumeScore()
        for z in range(gt.shape[0]):s.add(gt[z],ids[z],None)
        result.extend(dict(x,fg=fg,seed=t) for x in scan(s,np.bincount(ids.ravel()),v))
        del ids
        print(args,fg,t,flush=True)
    write(path,result);return result
if __name__=='__main__':
    arms=['N0','N2','FG1_C00_30k','FG1_CleanC0_100k_10k_at2k']
    with ProcessPoolExecutor(4) as pool:
        q=[pool.submit(quant,k) for k in split['val']+split['train']]
        rr=[pool.submit(task,pair) for pair in itertools.product(arms,split['val'])]
        if not (work/'gt_quantiles.csv').exists():write(work/'gt_quantiles.csv',[i.result() for i in q])
        rows=[r for f in rr for r in f.result()]
    def subset(f,t,n):return [x for x in rows if (float(x['fg']),float(x['seed']),int(x['nm3']))==(f,t,n)]
    base=subset(.6,.95,0)
    def objective(f,t,n):
        a=subset(f,t,n)
        assert len(a)==8
        return statistics.mean(float(x['PQ3D']) for x in a) if all(int(x['FN'])<=1.01*int(y['FN']) for x,y in zip(a,base)) else -1
    n=max(grid,key=lambda n:objective(.6,.95,n))
    f,t=max(itertools.product([.6,.55,.65],[.95,.90,.975]),key=lambda p:objective(*p,n))
    write(work/'internal_d4.csv',rows)
    lock=dict(nm3=n,fg=f,seed=t,internal_pq=[objective(.6,.95,0),objective(.6,.95,n),objective(f,t,n)])
    print(lock);(work/'lock.tmp').write_text(json.dumps(lock));(work/'lock.tmp').rename(work/'lock.json')
