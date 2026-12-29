from interfaces_cpu import *
import pandas as pd
df=pd.read_csv('supp_descriptors.csv')
rows=[]
for (m,c),x in df.groupby(['model','case']):
 s,g,t,p,S,n=load(m,c,'V0')
 z=dict(zip(x.pred,x.vox))
 cand=[(i,j) for j in p for i,h in p[j].items() if 2*h>=z[j]+n[i]-h]
 assert set(cand)==set(t.items())
 assert abs(2*x.iou.sum()/(s['GT']+s['pred'])-s['PQ'])<1e-9
 for feat in ['vox','nm3']:
  for cut in [0,15,100,500,1000,2000,5000,10000] if feat=='vox' else [0,2e6,5e6,9e6,15e6,20e6,30e6]:
   a=x[x[feat]>=cut]
   rows.append(dict(model=m,case=c,basis=feat,cut=cut,PQ=2*a.iou.sum()/(len(a)+s['GT']),recall=(a.tp>0).sum()/s['GT']))
save('size_curve.csv',rows)
print('no competing matches',len(df))
agg=df.groupby('model').agg(N=('vox','size'),GT_overlap=('keep','sum'),TP=('tp',lambda x:(x>0).sum()),empty_ring=('ring1',lambda x:(x==0).sum()),median_tokens1=('tok1','median'),median_tokens3=('tok3','median'),overlap1=('overlap1','mean'),overlap3=('overlap3','mean'))
print(agg.to_string())
agg.to_csv('token_stats.csv',mode='x')

