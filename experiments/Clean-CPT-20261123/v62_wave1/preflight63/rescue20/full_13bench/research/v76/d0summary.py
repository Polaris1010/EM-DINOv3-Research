from graph76 import *
from collections import defaultdict
rows=[];strata=[]
for f in sorted(A.glob('*10k_*.json')):
 x=read(f)
 base=[x['volume'],x['model']]
 for kind in sorted(set(j['kind'] for j in x['groups'])):
  g=[t for t in x['groups'] if t['kind']==kind]
  rows.append(base+[kind,len(g)]+[sum(t[i] for t in g) for i in ['TP','FP','FN','deficit']])
 for key in ['GT','P']:
  m=defaultdict(list)
  for i,n,o,b,z,ar,c,seed,hit in x[key]:
   for v in ['elongated' if ar>=3 else 'compact','z<8' if z<8 else 'z>=8','<1k' if n<1000 else '1k-10k' if n<10000 else '>=10k']+(['touch' if c else 'isolated'] if key=='GT' else []):
    m[v].append([n,o,b,int(not hit),int(o==0),int(o>0 and b<.5),int(seed==0)])
  for tag,a in m.items():
   vals=np.array(a)
   strata.append(base+[key,tag,len(a),sum(vals[:,0]),*vals[:,1:3].mean(0),*vals[:,3:].sum(0)])
 print(x['model'],x['volume'],sum(1 for q in x['GT'] if q[2]>0 and q[3]<.5),x['no_seed'],x['lost_match'])
for path,cols,data in [('components','volume model GT_P_components_2meansMany n TP FP FN contribution_to_1minusPQ',rows),('strata','volume model side stratum n voxels overlap bestIoU unmatched zero_overlap sub50 no_seed_GT_only',strata)]:
 with (A/(path+'.csv')).open('x') as f:
  w=csv.writer(f);w.writerow(cols.split());w.writerows(data)

