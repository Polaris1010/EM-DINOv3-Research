import sys,os,csv
from pathlib import Path
from collections import Counter
import numpy as np
from scipy import ndimage as nd
D=Path(__file__).resolve().parent
R=D.parent/'r2_survival_20261203'
sys.path[:0]=[str(D.parent/'routeA_3dflow_20261215'),str(R/'final_3d_unification')]
from final3d import volumes
from oracle import VolumeScore,metrics,intersections
assert os.environ['CUDA_VISIBLE_DEVICES']==''
def analyze(v):
 p=np.load(R/'final_3d_breakthrough/work/native_joint'/v.key/'norag_pp3.npy',mmap_mode='r')
 assert p.shape==v.shape
 s=VolumeScore();hit=Counter();prev=None;inside=miss=closed=breaks=adj=zero=0
 yy,xx=np.ogrid[-3:4,-3:4];disk=xx**2+yy**2<=9
 for z in v.score_indices:
    g,m=v.gt(z);a=p[z]
    if m is not None:g,a=[np.where(m,t,0) for t in (g,a)]
    s.add(g,a,None)
    fg=a>0
    ids=set(np.unique(g))-{0};found=set(np.unique(g[fg]))-{0}
    if prev is not None and prev[0]+1==z:
        common=ids&prev[1];adj+=len(common)
        zero+=len(common-set(np.unique(g[(g==prev[3])&(g>0)])))
        breaks+=len((prev[2]&common)-found)
    prev=z,ids,found,g
    core=(g>0)&(nd.minimum_filter(g,footprint=disk,mode='constant')==nd.maximum_filter(g,footprint=disk,mode='constant'))
    fn=core&~fg;inside+=core.sum();miss+=fn.sum()
    if fn.any():closed+=(fn&nd.binary_fill_holes(fg)).sum()
 q=metrics(s);deg=Counter();pred=set()
 for (i,j),n in s.overlaps.items():hit[i]+=n;deg[i]+=1;pred.add(j)
 n=len(s.gt);l=len(s.pred);tp=round(q['AP50_3D']*(n+l)/(1+q['AP50_3D']))
 h,t,u=map(int,s.semantic);rq=2*tp/(n+l)
 with open('gt_detail_'+v.key+'.csv','x') as f:
    w=csv.writer(f);w.writerow(['gt','coverage','fragments'])
    for i in s.gt:w.writerow([i,hit[i]/s.gt[i],deg[i]])
 return dict(volume=v.key,zero_fp=l-len(pred),zero_fp_rate=(l-len(pred))/max(l,1),unmatched_fp=l-tp,missed=n-len(deg),miss_rate=1-len(deg)/n,precision=h/max(u,1),recall=h/t,IoU=h/(t+u-h),RQ=rq,SQ=q['PQ3D']/rq if rq else None,core=inside,internal_fn=miss,closed=closed,open_fn=miss-closed,hit_drop=breaks,adjacent=adj,zero_overlap=zero,**q)
ref={x['volume']:x for x in csv.DictReader(open(D.parent/'routeA_3dflow_20261215/02_CONTROLS.csv')) if x['method']=='O5'}
assert len(ref)==17
for py in (False,True):
 for v in volumes({k for k in ref if ('pyra' in k)==py}):
    print('start',v.key,flush=True)
    r=analyze(v)
    for k in ['PQ3D','Dice3D','MAE3D','VI_merge','VI_split']:r['delta_O5_'+k]=float(ref[v.key][k])-r[k]
    with open('O5_FP_FN_BREAKDOWN.csv','a',newline='') as f:
        w=csv.DictWriter(f,r)
        if not f.tell():w.writeheader()
        w.writerow(r)
    print('done',v.key,flush=True)
