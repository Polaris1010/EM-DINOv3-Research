from pathlib import Path
import csv,json,numpy as np,hashlib
from sklearn.metrics import roc_auc_score
v=Path(__file__).parent
with (v/'competition_check.csv').open('x') as f:
 w=csv.writer(f);w.writerow('source n pos best_sameGT_nm best_miss_nm gray_same gray_diff margin_neg_auc margin_pos_auc median_candidates_if_256'.split())
 for p in sorted((v/'probe').glob('*.npz')):
  d=np.load(p);x=d['data'];x=x[x[:,10]==1]
  if not len(x) or len(set(x[:,9]))<2:continue
  r=d['radius'];dz,dy,dx=d['spacing']
  # Nominal lattice only, excludes missing support and smaller crops.
  yy,xx=np.indices((64,64));counts=[]
  for y,z in np.ndindex(64,64):counts.append(np.sum(((y-yy)*dy*4)**2+((z-xx)*dx*4)**2<=r*r))
  w.writerow([p.stem,len(x),int(x[:,9].sum()),*[np.median(x[x[:,11]==i,6]*r) for i in (1,0)],*[x[x[:,9]==i,1].mean() for i in (0,1)],roc_auc_score(x[:,9],x[:,3]),roc_auc_score(x[:,9],-x[:,3]),np.median(counts)])
with (v/'training_snapshot.csv').open('w') as f:
 w=csv.writer(f);w.writerow('run step loss elapsed grad gate0 gate1'.split())
 rows=[]
 for p in sorted((v.parent/'v75').glob('*10k/trace.jsonl')):
  a=[]
  for line in p.open():
   if not line.endswith('\n'):continue
   r=json.loads(line);a.append((r['data_sha'],r['target']))
   w.writerow([p.parent.name,r['update'],r['loss'],r['seconds'],r['proj_grad'],*r['gates'][:2]])
  rows.append(a);print(p.parent.name,len(a))
 n=min(map(len,rows))
 print('paired',n,all(x[:n]==rows[0][:n] for x in rows))

