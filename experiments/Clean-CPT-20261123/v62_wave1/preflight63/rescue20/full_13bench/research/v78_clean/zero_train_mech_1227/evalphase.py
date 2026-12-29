from pre import *
import pandas as pd
from sklearn.metrics import average_precision_score as AP,roc_auc_score as ROC
G=U/'abba'
rows=[]
for i in range(4):assert (G/f'end{i}.json').is_file()
for m,j in [('P',0),('C0',1)]:
 for k in V:
  df=pd.concat([pd.read_csv(G/f'probe{i}_{k}.csv') for i in [j,j+2]],ignore_index=True)
  assert df.y.mean()==.5 and not df.duplicated(['window','query','phase','method','cycle']).any()
  for (ph,met,off),s in df.groupby(['phase','method','cycle']):
   y=s.y.to_numpy();assert y.mean()==.5
   v=dict(model=m,case=k,phase=ph,method=met,cycle=off,N=len(s),pos=mean(y),pairs=len(s[s.y==1].drop_duplicates(['id0','id1'])),error=s.error.mean(),energy=s.signal.mean(),noise=rate(s.error.sum(),s.signal.sum()) if off>=0 else None,diff1=s.diff1.mean(),diff2=s.diff2.mean())
   for col in ['center','weighted']:
    w=s[col].to_numpy()
    v[col+'AP']=AP(y,w);v[col+'ROC']=ROC(y,w);v[col+'gap']=mean(w[y==1])-mean(w[y==0])
   rows.append(v)
  print(m,k,len(df),flush=True)
table(G/'metrics.csv',rows)
df=pd.DataFrame(rows);df['source']=df.case.str.split('_').str[0]
a=df.groupby(['model','source','phase','method','cycle']).mean(numeric_only=True)
a.to_csv(G/'bysource.csv')
b=a.groupby(['model','phase','method']).mean()
b.to_csv(G/'macro.csv')
for m in ['P','C0']:
 for ph in [1,2,3]:
  t=b.loc[m,ph]
  assert t.loc['A','centerAP']==t.loc['repeat','centerAP']
  print(m,ph,[(x,round(float(t.loc[x,col]),4)) for x,col in [('A','centerAP'),('dual','centerAP'),('A','weightedAP'),('ABAB','weightedAP'),('ABBA','weightedAP')]])
dump(G/'review_ready',dict(sha=sha(G/'metrics.csv')))
