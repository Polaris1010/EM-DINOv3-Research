"""Replay the original D4 inference into separate scratch directories, collect the overlap graph before disposal."""
import os,sys,json,math
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent
r=here/'rescue20'
name,key=sys.argv[1:]
hist=name in ('N0','N2','N3')
if hist:
    original=r/(name+'_'+key)
    run='v63_'+name+'_2k'
else:
    assert name in ('FG1_C00_30k','FG1_C01-aug_30k')
    os.environ['BC_ARM']=name[4:-4]
    original=r/name/key
    run=str(r/name)
ref=json.loads((original/'D4.json').read_text())
path=here/('history20.py' if hist else 'bc_score20.py')
src=path.read_text().split("if __name__")[0]
assert src.count("(out/'D4.json').write_text")==1
src=src.replace("(out/'D4.json').write_text","collect(s,out)\n    (out/'D4.json').write_text")
def collect(score,out):
    from oracle import sparse,maximum_bipartite_matching
    import numpy as np
    m=score.result()
    for k in ['Dice3D','PQ3D','gt_instances','pred_instances']:
        assert math.isclose(m[k],ref[k],abs_tol=1e-8,rel_tol=0),(name,key,k,m[k],ref[k])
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
    print(row,flush=True)
    (out/'diag.json').write_text(json.dumps(row))
scope={'__file__':str(path),'__name__':'replay','collect':collect}
sys.argv=[str(path),key,'unused',run,'on']
exec(compile(src,str(path),'exec'),scope)
scope['torch'].set_num_threads(2)
import tempfile
out=Path(tempfile.mkdtemp(prefix=name+'_'+key+'_',dir=r/'pq_replay'))/'scores'
scope['main'](key,out)
(out/'diag.json').rename(r/'pq_replay'/(name+'_'+key+'.json'))
