from pathlib import Path
import json,csv,statistics,collections
r=Path('rescue20')
def rows(f):return list(csv.DictReader(f.open()))
def read(f):return json.loads(f.read_text())
old='C00_30000_cem';new='C00-sqrtN_30000_cem'
out=[]
for name in [old,new]:
 for x in rows(r/'bench'/name/'results'/name/'summary.csv'):
    out.append(dict(model=name,**x))
 for v in ['jiang25_vol2','muller21_high_c1']:
    if name==new:b=read(r/'post21'/('FG1_sqrtN_30k_'+v)/'D4_full.json')
    else:b=next(x for x in rows(r/'FULL_METRICS_WITH_AP.csv') if x['model']=='FG1_C00_30k' and x['scope']==v)
    out.append({**b,'model':name,'split':'D4','group':v})
with (r/'sqrt_comparison.csv').open('x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in out for k in x)));w.writeheader();w.writerows(out)
def delta(split,k):
 def get(n):return statistics.mean(float(x[k]) for x in out if x['model']==n and x['split']==split and (split=='D4' or x['group']=='ALL'))
 return get(new)-get(old)
d=[delta('D4','PQ3D'),delta('D4','Dice3D'),delta('cem_validation','PQ')]
c=collections.Counter()
for rank in range(3):
 for x in map(json.loads,(r/'C00-sqrtN/formal'/f'steps_rank{rank}.jsonl').open()):c.update(x['sources'])
with (r/'sqrt_decision.md').open('x') as f:
 print('# Source sampling review',dict(c),file=f)
 print('Delta D4 PQ, Dice and CEM-validation PQ',d,file=f)
 print('Candidate for manual 100k review' if min(d)>0 else 'No 100k recommendation under the joint improvement criterion',file=f)
 print('External scores are descriptive only. Single seed. No automatic training.',file=f)
