from base import *
from itertools import combinations
def collect(k):
 p,q=[json.load(tag(i,k).open()) for i in (0,1)]
 adjacent={(x['gt1'],x['gt2']) for x in json.load((U/'pairs'/(k+'.json')).open())['pairs']}
 by=defaultdict(list)
 for i in p['hit']:
  for j in q['mapping'].get(i,[]):by[j].append(i)
 hits=set()
 for pred,ids in by.items():
  for a,b in combinations(sorted(ids,key=int),2):
   if (a,b) in adjacent or (a in q['hit'] and b in q['hit']):continue
   hits.add((a,b))
 rows=[]
 for a,b in hits:
  i,j=[set(q['post'].get(t,[])) for t in (a,b)]
  rows.append(dict(case=k,gt1=a,gt2=b,stage='shared_seed' if i&j else 'ws_bridge' if i and j else 'one_missing' if i or j else 'both_missing'))
 return rows
if __name__=='__main__':
 for k in allkeys:
  if not (U/'pairs'/(k+'.json')).exists():continue
  a=collect(k)
  if a:print(k,len(a),Counter(x['stage'] for x in a))
