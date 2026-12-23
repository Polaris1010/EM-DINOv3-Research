import numpy as np,json,csv
from collections import Counter,defaultdict
from pathlib import Path
A=Path(__file__).parent
def report(d):
 rs=[]
 for p in (A/d).glob('*.json'):
  k,j,t=p.stem.rsplit('-',2)
  for r in json.loads(p.read_text()):
   rs.append(dict(key=k,index=j,step=t,kind=r['kind'],censored=r['censored'],pixel=r['pixel'],contact=r['contact'],vote=r['weighted_vote'],local=r['local'],**r['delta']))
 if not rs:return
 with (A/(d+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
 print(d,len(rs))
 for c in [0,1]:
  subset=[r for r in rs if r['censored']==c]
  a=[r for r in subset if abs(r['PQ3D'])>1e-8]
  print('censored',c,len(subset),'nonzero',len(a),Counter(np.sign(r['PQ3D']) for r in a),'sources',Counter(r['key'] for r in a))
  for v in ['pixel','contact','vote','local']:
   print(v,sum(r[v]*r['PQ3D']<0 for r in a),sum(r[v]*r['PQ3D']>0 for r in a))
  print('disjoint signs',sum(r['Merge']*r['Split']<0 for r in subset))
  gr=defaultdict(list)
  for r in a:gr[r['key'],r['index'],r['kind']].append(r['PQ3D'])
  print('region',len(gr),'multi',sum(len(x)>1 for x in gr.values()),'flip',sum(min(x)<0<max(x) for x in gr.values()))
for d in ['labels','expanded']:report(d)

