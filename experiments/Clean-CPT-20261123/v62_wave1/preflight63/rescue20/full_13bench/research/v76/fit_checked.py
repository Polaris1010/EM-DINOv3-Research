import csv,json,numpy as np
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from collections import Counter
A=Path(__file__).parent
assert (A/'matchset/DONE').is_file()
rows=[]
for p in sorted((A/'matchset').glob('*.json')):
 k,i,t=p.stem.rsplit('-',2)
 source=k.split('_')[0]
 for r in json.loads(p.read_text()):
  rows.append((source,p.stem,r))
X=np.asarray([r['vector'] for _,_,r in rows])
Y=np.array([r['delta']['PQ3D'] for _,_,r in rows])
src=np.array([k for k,_,_ in rows])
print(len(Y),Counter(src),Counter(np.sign(Y)),Counter(src[Y!=0]))
f=(A/'oof_checked.csv').open('x'); w=csv.writer(f)
w.writerow(['key','center','target','match','p_pos','p_neg','p_neutral','contact','pixel','confidence','disagreement'])
for s in sorted(set(src)):
 tr=src!=s;te=~tr
 if len(set(np.sign(Y[tr])))<3: print(s,'missing class');continue
 def reg(y):return make_pipeline(StandardScaler(),Ridge(alpha=48.)).fit(X[tr],y[tr]).predict(X[te])
 u=reg(Y)
 prob=make_pipeline(StandardScaler(),LogisticRegression(C=.02,max_iter=1000)).fit(X[tr],np.sign(Y[tr])).predict_proba(X[te])
 regc,regp=[reg(np.asarray([r[q] for _,_,r in rows])) for q in ('vote','pixel')]
 for i,idx in enumerate(np.flatnonzero(te)):
  _,k,r=rows[idx];w.writerow([k,r['center'],Y[idx],u[i],*prob[i,[2,0,1]],regc[i],regp[i],r['conf'],r['dis']])
 print(s,len(u),np.mean(u>0),np.mean(abs(u-Y[te])))
f.close()

