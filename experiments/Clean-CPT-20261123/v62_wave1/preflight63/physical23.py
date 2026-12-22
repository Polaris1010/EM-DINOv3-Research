import sys,json,os,math,csv,statistics as st,pickle
from pathlib import Path
from summary23b import *
sys.path.insert(0,str(Path('../../routeA_3dflow_20261215').resolve()))
from oracle import VolumeScore,sparse,maximum_bipartite_matching
from collections import Counter
import numpy as np
def filtered(p,k):
    s,counts=pickle.load(p.open('rb'))
    keep={j for j in s.pred if counts[j]>=k}
    h=VolumeScore();h.gt=s.gt;h.n=s.n
    h.pred=Counter({j:s.pred[j] for j in keep})
    h.overlaps=Counter({(i,j):n for (i,j),n in s.overlaps.items() if j in keep})
    h.semantic=np.array([sum(h.overlaps.values()),sum(h.gt.values()),sum(h.pred.values())])
    x=h.result()
    rq=2*x['AP50_3D']/(1+x['AP50_3D'])
    tp=round((len(h.pred)+len(h.gt))*rq/2)
    return dict(PQ3D=x['PQ3D'],Dice3D=x['Dice3D'],AP50=x['AP50_3D'],AP75=x['AP75_3D'],F1_50=rq,F1_75=2*x['AP75_3D']/(1+x['AP75_3D']),RQ=rq,SQ=x['PQ3D']/rq if rq else 0,FP=len(h.pred)-tp,FN=len(h.gt)-tp)
def post():
 t=[];eligible=[D[i] for i in (0,2,4,5)]
 for m in eligible:
    for v in vs:
        f=r/'post21'/(m+'_'+v)/'metrics.csv'
        if not f.exists():continue
        data=rows(f)
        if len(data)!=20:continue
        base=data[0]
        for x in data:
            for k in ('PQ3D','Dice3D','RQ','SQ','AP50','AP75','F1_50','F1_75','FP','FN','FP_lt1000'):
                x['vs_D4_'+k]=float(x[k])-float(base[k])
            t.append(x)
 note='Internal sensitivity only. Physical cutoff will maximize equally weighted mean PQ3D over four models and two development volumes at original .60/.95; smaller cutoff breaks ties. No external threshold selection.'
 if len(t)==160:
    scores={n:st.mean(float(x['PQ3D']) for x in t if float(x['fg'])==.6 and float(x['seed'])==.95 and int(x['filter_nm3'])==n) for n in (0,1000000,4000000,9000000)}
    best=max(scores,key=scores.get)
    lock=a/'physical_lock.json'
    if not lock.exists():
        with lock.open('x') as f:json.dump(dict(nm3=best,internal=scores),f)
    assert best==read(lock)['nm3']
    note+=f' Locked {best} nm³. Internal means {scores}.'
    for m in eligible:
        for v in sorted(mb|set(me)|{py}):
            d=a/'volumes'/(m+'_'+v)
            if not (d/'done.json').exists():continue
            p=read(d/'done.json')
            k=math.ceil(best/math.prod(p['spacing']))
            z=filtered(d/'stats.pkl',k)
            t.append(dict(model=m,volume=v,filter_nm3=best,extra_min_voxels=k,**z,**{'vs_D4_'+j:v1-p.get(j+'_3D',p.get(j)) for j,v1 in z.items()}))
 if t:
    save(r/'PQ3D_POSTPROC_DIAG.csv',t)
    q=[dict(x,model=x['model']+' '+x['volume']+' '+str(x['filter_nm3'])) for x in t if float(x.get('fg',.6))==.6 and float(x.get('seed',.95))==.95]
    write(r/'PQ3D_POSTPROC_DIAG.md','# D4 physical filter\n\n'+info+'\n\n'+note+'\n\n'+table(q,'FP FN FP_lt1000 PQ3D AP50 AP75 F1_50 F1_75 vs_D4_PQ3D vs_D4_FP vs_D4_FN'.split()))
 return len(t)
if __name__=='__main__':
 main();print('post',post())
