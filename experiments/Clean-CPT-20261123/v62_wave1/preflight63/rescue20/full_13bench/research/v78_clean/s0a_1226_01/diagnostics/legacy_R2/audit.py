import json,csv,datetime,hashlib
from pathlib import Path
from collections import Counter,defaultdict
w=Path(__file__).parent;v=w.parent;a=v.parent/'v75';u=a.parents[1]
vols=['jiang25_vol2','muller21_high_c1']
def read(p):return json.loads(p.read_text())
def save(key,rs):
 with (w/key).open('x') as f:
  writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)))
  writer.writeheader();writer.writerows(rs)
scores=[]
for name in ['S7','G3','G5']:
 d=a/(name+'_FG1_10k')
 info=read(d/'DONE.json')
 assert info['actual']==10000
 print(name,info['seconds'],info['sequence'][:12])
 for t in (2000,10000):
  for k in vols:
   q=read(a/f'{name}_{t}_{k}.json');scores.append(q)
   print(name,t,k,round(q['Dice3D'],5),round(q['PQ3D'],5))
save('paired_previous.csv',scores)
save('all_d46.csv',[read(p) for p in sorted((v/'seed76').glob('*.json'))])
for k in vols:
 for m in [2,3]:
  print(k,m,[(tag,round(read(v/'seed76'/f'{k}_{m}_{tag}.json')['PQ3D'],5)) for tag in ['H000','H001','H010','H011','H111','K000','K111']])
 pairs={}
 for m in range(4):
  z=defaultdict(dict)
  with (v/'seed76'/f'stages_{k}_{m}.csv').open() as f:
   for r in csv.DictReader(f):z[int(r['stage'])][r['gt']]=r
  pairs[m]=z
 rows=[]
 for h,j in [(0,1),(0,2),(0,3),(1,3),(2,3)]:
  ct=Counter()
  for g,r in pairs[h][2].items():
   def state(m):
    a=pairs[m][2][g];d,s=int(a['degree']),int(a['shared'])
    return 0 if not d else 1+s if d==1 else 3 if not s else 5 if d==s else 4
   x,y=[int(pairs[m][4][g]['matched']) for m in (h,j)]
   ct[int(r['touch']),state(h),state(j),x,y]+=1
  assert sum(ct.values())==len(pairs[h][2])
  for (touch,x,y,i,l),n in ct.items():rows.append(dict(src=h,dst=j,touch=touch,z0=x,z1=y,matched_before=i,matched_after=l,n=n))
  if h==0 and j==3:
   for b in [0,1]:
    for c in [0,1]:
     rs=[(i,l,n) for (touch,x,y,i,l),n in ct.items() if touch and (x in (2,4,5))==b and (y in (2,4,5))==c]
     print(k,b,c,sum(n for i,l,n in rs),sum((1-i)*n for i,l,n in rs),sum((1-l)*n for i,l,n in rs))
 save('states_'+k+'.csv',rows)
with (u/'STATE_AND_DECISIONS.md').open('a') as f:
 print("""
## R2 T0 Dec 23 06:13:31 UTC / 14:13:31 Beijing. Review Dec 26 same time.
CCFA-Skills 0.13.0 local tmp/ccfa_read_1215. Manual use of idea-reviewer, literature-searcher, idea-optimizer, experiment-designer, integrity-auditor and strict-idea-review, rubric, calibration, expert-panel, review-output-standards. Single reviewer. Concept separated from resources. D7 both roles may interact. D8 strict nonzero primary, sensitivity 8 overlapping voxels and purity >=.01 applied jointly. D9 candidate proposals must not depend on identities. Prior TIGER and MALIS overlap means only conditional incremental value is at issue. C6 training-only transformations. C7 contact emphasis sixfold, C8 pure CNN D output, C9 local signed bottleneck. Paired FG1 trace, seed 20261015, cosine SGD 10000 updates, identical BCD deep supervision, locked physical filter. No selection on external scores. Existing runs and CPU queues retained. No CPT.
""",file=f)

