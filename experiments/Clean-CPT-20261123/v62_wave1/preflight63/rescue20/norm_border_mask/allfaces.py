"""All contact faces, including locations excluded from D4 foreground. No decoder changes."""
from inputs import D,out,data
from scipy import ndimage as nd
import numpy as np,json,sys,csv
from collections import defaultdict
k=sys.argv[1]
base=D/'rescue20/full10k_three_tracks/internal'/('N2cos29_10k_10000_'+k)
p,b=[np.load(base/(v+'.npy'),mmap_mode='r') for v in ('fg','edge')]
t=data(k)['mito'][:]
seed,n=nd.label((p>.95)&(b<.5),structure=np.ones((3,3,3)),output=np.int32)
pop=np.zeros(n+1,np.int64)
for plane in seed:pop+=np.bincount(plane.ravel(),minlength=n+1)
for plane in seed:plane[pop[plane]<20]=0
rows=[]
for z in range(0,len(t),12):
 end=min(z+12,len(t));s=slice(z,end+1);a=t[s]
 for ax in range(3):
  l=[slice(0,end-z),slice(None),slice(None)];r=l.copy()
  l[ax]=slice(None,-1);r[ax]=slice(1,None)
  l,r=tuple(l),tuple(r)
  q=(a[l]>0)&(a[r]>0)&(a[l]!=a[r])
  if not q.any():continue
  rows.append(np.stack([x[h][q] for x in [a,p[s],b[s],seed[s]] for h in [l,r]],axis=1))
x=np.concatenate(rows)
u,v,f1,f2,b1,b2,s1,s2=x.T
pair=np.sort(x[:,:2],axis=1).astype(int)
bridge=(s1==s2)&(s1>0)
hits=np.stack([pair[:,0],pair[:,1],bridge],axis=1)
def stat(m):
 n=x[m]
 bb=n[:,4:6].ravel()
 return dict(faces=len(n),pairs=len(np.unique(pair[m],axis=0)),b50=np.median(bb),b90=np.percentile(bb,90),b99=np.percentile(bb,99),b_ge05=np.mean(bb>=.5),bridge_faces=int(bridge[m].sum()),bridge_pairs=len(np.unique(pair[m&bridge],axis=0)),bridge_markers=len(np.unique(s1[m&bridge])))
ans=stat(u>0)
print(k,ans)
(out/(k+'_allfaces.json')).write_text(json.dumps(ans,default=float))
with (out/(k+'_allfaces.csv')).open('x') as h:
 w=csv.writer(h);w.writerow(['gt_a','gt_b','contact_faces','bridged_faces'])
 for row in np.unique(pair,axis=0):
  m=(pair==row).all(1);w.writerow([*row,m.sum(),bridge[m].sum()])
