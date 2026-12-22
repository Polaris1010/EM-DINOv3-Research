"""Joint decision fixed before internal comparison. Never read external results for the gate."""
from inputs import out
import json
names=['N2cos29_10k','FG1_BF26_6k']
keys=['jiang25_vol2','muller21_high_c1']
def read(f):return json.loads(f.read_text())
def scores(n,k):
 def load(t):
  return read(out/(n+'_'+k+'_'+t)/'score.json')
 orig=load('clean_orig')
 adj=orig if read(out/(k+'_clean_mask.json'))['reuse'] else load('clean_mask')
 return [orig['full'],adj['full'],orig['support'],load('pad_orig')['support'],load('pad_mask')['support']]
def decide():
 # absolute tolerance 0.005 on clean PQ and Dice. Require visible challenge
 # and recovery of >= half of material losses for each model, no damage elsewhere.
 results={}
 for n in names:
  per=[]
  for k in keys:
   a,b,c,d,e=scores(n,k)
   normal=all(b[x]>=a[x]-.005 for x in ['PQ','Dice'])
   rec=all(e[x]>=d[x]-.005 and (c[x]-d[x]<.01 or e[x]-d[x]>=.5*(c[x]-d[x])) for x in ['PQ','Dice'])
   per.append(dict(volume=k,normal=normal,recovery=rec,challenge=c['PQ']-d['PQ']>=.01))
  results[n]=per
 ok=all(all(r['normal'] and r['recovery'] for r in rows) and any(r['challenge'] for r in rows) for rows in results.values())
 return {'pass':ok,'checks':results}
if __name__=='__main__':
 d=decide()
 with open(out/'gate.json','x') as f:json.dump(d,f,indent=2)
 print(d)
