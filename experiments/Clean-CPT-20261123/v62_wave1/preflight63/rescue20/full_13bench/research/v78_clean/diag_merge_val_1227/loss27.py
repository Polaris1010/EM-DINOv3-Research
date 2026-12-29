from base import *
L=[]
for j in range(2):
 rows=[json.loads(x) for x in (env('hz'[j==0])/models[j]/'trace.jsonl').open()]
 assert len(rows)==10000
 for i in (2000,6000,10000):
  assert rows[i-1]['update']==i
  for s in ['step','me2','cem','all']:
   u=rows[i-1:i] if s=='step' else [t for t in rows[i-200:i] if s=='all' or s in t['domain'].lower()]
   L.append(dict(model=['P0','C0'][j],step=i,scope=s,domain=u[-1]['domain'] if s=='step' else s,n=len(u),**{q:np.mean([t[q] for t in u]) for q in ('L_B','L_C','L_D')}))
table(U/'loss.csv',L)
