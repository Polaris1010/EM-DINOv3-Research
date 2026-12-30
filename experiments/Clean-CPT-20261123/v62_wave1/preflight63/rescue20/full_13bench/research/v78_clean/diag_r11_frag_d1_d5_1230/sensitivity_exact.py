from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
a=Path(__file__).resolve().parent
p=pd.read_csv(a/'oof.csv',float_precision='round_trip')
g=p.groupby(['case','seed','pair'])[['width','dist']]
assert (g.size()==2).all() and p.groupby(['case','seed','pair']).same.sum().eq(1).all()
diff=(g.transform('max')/g.transform('min')).max(axis=1)
assert (diff<=2+1e-10).all()
out=[]
for rule,df in [('all',p),('within_25pct',p[diff<=1.25])]:
 for probe in ['D5a','D5b']:
  for m in ['P0','Clean-C0_100k','BCD']:
   q=[]
   for s,z in df.groupby('source'):
    score=z[probe+'_'+m]
    q.append(dict(rule=rule,probe=probe,model=m,source=s,n=len(z),AUC=roc_auc_score(z.same,score),AP=average_precision_score(z.same,score)))
   z=pd.DataFrame(q)
   out+=q+[dict(rule=rule,probe=probe,model=m,source='macro',n=len(df),AUC=z.AUC.mean(),AP=z.AP.mean(),drop_min=((z.AUC.sum()-z.AUC)/(len(z)-1)).min(),drop_max=((z.AUC.sum()-z.AUC)/(len(z)-1)).max())]
out=pd.DataFrame(out)
out.to_csv(a/'d5_robust.csv',index=False)
print(out[out.source=='macro'].round(4).to_string(index=False))
b=pd.read_csv(a/'transitions.csv',low_memory=False)
b=b[(b.comparison=='H->IB')&b.added_bulk.eq(1)]
b.to_csv(a/'new_bulk_by_id.csv',index=False)
print(b.groupby('view')[['N','lost','gained']].sum())
d=pd.read_csv(a/'d3_paired.csv')
d['dmulti']=d.multiIB-d.multi;d['dbulk']=d.bulkIB-d.bulk
v=d.groupby(['source','case','seed'])[['dmulti','dbulk','bulk','bulkIB','multi','multiIB']].mean().groupby(['source','seed']).mean().groupby('source').mean()
v.to_csv(a/'d3_effects.csv')
from itertools import product
for term in ['dmulti','dbulk']:
 obs=v[term].mean()
 sim=np.array([(v[term]*w).mean() for w in product([1,-1],repeat=8)])
 print(term,obs,(abs(sim)>=abs(obs)-1e-12).mean())

