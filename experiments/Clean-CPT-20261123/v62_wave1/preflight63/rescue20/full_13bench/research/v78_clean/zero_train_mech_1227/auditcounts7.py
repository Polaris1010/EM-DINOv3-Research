from plan import *
import pandas as pd
X=U/'geometry'
w=pd.read_csv(X/'interfaces.csv')
w=w[w.axis=='all']
a=w.groupby(['case','lo','hi']).sum(numeric_only=True)
a['sides']=w.groupby(['case','lo','hi']).size()
for t in ['own','physical']:
 a[t+'_rate']=a[t]/a.n
a.to_csv(X/'bypair.csv')
print('2 complete',sum(a.sides==2),len(a),'both',(a[a.sides==2].own_rate.mean()),a[a.sides==2].physical_rate.mean())
p=pd.read_csv(X/'grid_cases.csv')
print(p.contact_conflict.sum(),p.contact.sum(),p.conflict.sum(),p.n.sum())
print(sum(read(X/(k+'.audit'))['voxels'] for k in V))
out=[]
for m in M:
 h=pd.read_csv(U/'fusion'/('patch'+m+'.csv'))
 for l,u in h.groupby('layer'):
  out.append(dict(model=m,layer=l,patches=len(u),rho=u.rho.mean(),point=u.point.mean(),r=u.r.mean(),x=u.x.mean(),ratio_global=u.r.sum()/u.x.sum(),small=u.small.sum(),gate=u.gate.mean(),in_norm=u.norm_in.mean(),out_norm=u.norm_out.mean(),median_avg=u['median'].mean(),p95_avg=u.p95.mean()))
table(U/'fusion'/'paired_scales.csv',out)
for t in ['own','physical']:
 v=pd.read_csv(X/'G1.csv')
 print(t,(v.touch*v['touch'+('phys' if t=='physical' else t)]).sum(),v.touch.sum())
print('sum seconds')
q=[read(result(m,k,j))['info'] for m in M for k in V for j in order(m)]
q=pd.DataFrame(q);q=q[q.variant!='unit']
print(len(q),q.GPU_seconds.sum()/3600,q.GiB.max(),q.rss.max())
print(q.groupby('model').GPU_seconds.sum())
