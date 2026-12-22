import math,json,pickle,csv,sys
from pathlib import Path
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from inputs import out,D
class Score:pass
class Load(pickle.Unpickler):
 def find_class(self,mod,name):
  if name=='VolumeScore':return Score
  if mod.startswith('numpy') or mod in ('collections','builtins'):return super().find_class(mod,name)
  raise ValueError(mod,name)
def measure(r,s,c):
 cut=math.ceil(15000000/math.prod(json.load(open(r/'done.json'))['spacing']))
 p={j:n for j,n in s.pred.items() if c[j]>=cut}
 g=s.gt
 gi={x:i for i,x in enumerate(sorted(g))};pi={x:i for i,x in enumerate(sorted(p))}
 pairs=[(gi[i],pi[j]) for (i,j),v in s.overlaps.items() if j in p and 3*v>=g[i]+p[j]]
 hit=set()
 if pairs:
  mat=csr_matrix(([1]*len(pairs),tuple(zip(*pairs))),shape=(len(g),len(p)))
  keys=sorted(p)
  hit={keys[int(j)] for j in maximum_bipartite_matching(mat,perm_type='column') if j>=0}
 fp=p.keys()-hit
 return dict(min_voxels=cut,FP=len(fp),full_lt1000=sum(c[j]<1000 for j in fp),full_lt128=sum(c[j]<128 for j in fp),roi_lt1000=sum(p[j]<1000 for j in fp),roi_lt128=sum(p[j]<128 for j in fp),cross_roi_fp=sum(p[j]<c[j] for j in fp))
a=D/'rescue20/full10k_three_tracks'
rows=[]
def record(r,x,kind):
 with open(r/'stats.pkl','rb') as f:s,c=Load(f).load()
 z=measure(r,s,c)
 for v,w in [('FP','FP'),('roi_lt128','FP_lt128'),('roi_lt1000','FP_lt1000')]:
  if w in x:assert z[v]==int(float(x[w])),(r,z,x)
 rows.append(dict(model=x['model'],volume=x['volume'],origin=kind,**z))
for x in csv.DictReader(open(a/'speed99/cached_3d_by_volume.csv')):
 record(D/'rescue20/extra23/volumes'/(x['model']+'_'+x['volume']),x,'legacy')
for r in sorted((a/'volumes').glob('*cos29*')):
 if (r/'done.json').exists() and (r/'stats.pkl').exists():
  record(r,json.load(open(r/'done.json')),'cos29')
with open(out/'fp_breakdown.csv','x') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('verified',len(rows),flush=True)
