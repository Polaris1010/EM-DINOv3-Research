from pathlib import Path
import csv,numpy as np,collections
w=Path(__file__).parent
d=list(csv.DictReader(open(w/'d8_identity.csv')))
with open(w/'identity_losses.csv','x') as f:
 out=csv.writer(f);out.writerow(['volume','mode','contact','Z_initial','Z_final','lost_exclusive','changed_partners','count','new_failure','recovered','persistent_failure','persistent_correct'])
 for vol in sorted(set(t['volume'] for t in d)):
  for mode in ['strict','sens']:
   def sub(m):return {r['gt']:r for r in d if r['model']==str(m) and r['volume']==vol and r['mode']==mode}
   x,y=sub(0),sub(3)
   ct=collections.defaultdict(lambda:np.zeros(4,int))
   for i,a in x.items():
    b=y[i];l=int(a['exclusive'])-int(b['exclusive'])
    p=a['partners']!=b['partners']
    ix={('1','0'):0,('0','1'):1,('0','0'):2,('1','1'):3}[a['matched'],b['matched']]
    ct[a['touch'],int(a['Z']),int(b['Z']),l,p][ix]+=1
   assert sum(v.sum() for v in ct.values())==len(x)==len(y)
   for key,v in ct.items():out.writerow([vol,mode,*key,v.sum(),*v])
   for name,fn in [('all',lambda a,b,l,p:True),('lost_ind',lambda a,b,l,p:l==1),('shared_both',lambda a,b,l,p:a in (2,4,5) and b in (2,4,5)),('shared_lost_ind',lambda a,b,l,p:a==4 and b in (2,5))]:
    z=sum((v for (u,a,b,l,p),v in ct.items() if u=='1' and fn(a,b,l,p)),np.zeros(4,int))
    print(vol[:2],mode,name,z.sum(),*z)
