from core import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut
A=Path(os.environ['out'])
rows=[];X=defaultdict(list);audit=[]
for k in V:
 data=read(A/(k+'.query'))
 r=data['pairs'];rows.extend(r)
 for seed,n,same,other in data['counts']:
  audit.append(dict(case=k,seed=seed,candidates=n,pure_same=same,pure_other=other,matched_pairs=sum(z['seed']==seed for z in r)//2))
 if not r:continue
 for m in ['P0','Clean-C0_100k']:
  a=np.load(A/(k+'.'+m+'.npy')).reshape(len(r),3,1024).astype('d')
  a/=np.linalg.norm(a,axis=-1,keepdims=True).clip(1e-10)
  X['D5a',m].extend(a[:,0])
  X['D5b',m].extend((a[:,1]*a[:,2]).sum(1)[:,None])
 for z in r:
  b=np.array([z['bcd'+str(u)+str(j)+str(w)] for u in range(3) for j in range(3) for w in range(4)]).reshape(3,12)
  X['D5a','BCD'].append(b[0])
  X['D5b','BCD'].append(np.r_[(b[1]+b[2])/2,abs(b[1]-b[2])])
table(A/'query_coverage.csv',audit)
groups=np.array([x['source'] for x in rows]);y=np.array([x['same'] for x in rows])
results=[]
for (probe,model),xx in X.items():
 x=np.array(xx);assert np.isfinite(x).all() and len(x)==len(y)
 for tr,te in LeaveOneGroupOut().split(x,y,groups):
  assert not set(groups[tr])&set(groups[te]) and y[te].mean()==.5
  pipe=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,solver='liblinear',random_state=20261230))
  pipe.fit(x[tr],y[tr]);score=pipe.predict_proba(x[te])[:,1]
  rec=dict(probe=probe,model=model,source=groups[te[0]],N=len(te),Ntrain=len(tr),AUROC=auc(y[te],score),AUPRC=ap(y[te],score))
  if probe=='D5b' and model!='BCD':
   rec.update(cos_same=x[te][y[te]==1].mean(),cos_contact=x[te][y[te]==0].mean(),raw_AUC=auc(y[te],x[te,0]))
  results.append(rec)
  for i,w in zip(te,score):
   rows[i][probe+'_'+model]=w
   if probe=='D5b' and model!='BCD':rows[i]['cos_'+model]=x[i,0]
 sub=[r for r in results if r['probe']==probe and r['model']==model]
 results.append(dict(probe=probe,model=model,source='equal_available',N=len(y),sources=len(sub),AUROC=mean([s['AUROC'] for s in sub]),AUPRC=mean([s['AUPRC'] for s in sub])))
 print(results[-1])
table(A/'d5_probe.csv',results)
table(A/'oof.csv',rows)
