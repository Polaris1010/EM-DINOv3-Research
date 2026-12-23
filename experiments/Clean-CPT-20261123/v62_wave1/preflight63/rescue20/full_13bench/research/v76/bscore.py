from probe import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
def read(k):return np.load(out/(k+'.npz'))['data']
def classifier():
 return make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000))
train=np.concatenate([read(k)[::3] for k in split['train']])
c=train[train[:,10]==1]
model=classifier().fit(c[:,:9],c[:,9])
null=classifier().fit(train[:,:9],train[:,15])
with (A/'b76.csv').open('x') as f:
 w=csv.writer(f);w.writerow('key axis subset n positives R1 R5 AUROC AP dz_nm radius secs reserved'.split())
 for k in split['val']+split['train']:
  d=np.load(out/(k+'.npz'));x=d['data'];y=x[:,9]
  for tag,m in dict(contact=x[:,10]>0,thin=x[:,13]>0,dense=x[:,14]>0,ends=x[:,15]>0,all=x[:,9]>=0).items():
   valid=m&(x[:,15]==0)
   hit=x[valid,11:13].mean(0) if valid.any() else [None,None]
   for j in range(6):
    p=x[m,j] if j<5 else model.decision_function(x[m,:9]) if m.any() else []
    row=[k,'B'+str(j),tag,int(m.sum()),int(y[m].sum()),*(hit if j==2 else [None]*2),*metric(y[m],p),d['spacing'][0],d['radius'],d['elapsed'],d['peak']]
    w.writerow(row)
    if tag=='contact' and k in split['val']:print(row[:9])
  w.writerow([k,'null','ends_vs_present',len(x),int(x[:,15].sum()),None,None,*metric(x[:,15],null.decision_function(x[:,:9]))])

