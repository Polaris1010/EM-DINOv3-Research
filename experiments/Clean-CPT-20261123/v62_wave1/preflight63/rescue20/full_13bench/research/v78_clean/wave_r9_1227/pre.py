from record8 import *
for s,h,c in [('S0','H-15 comparable','hash or ROI mismatch'),('S1','nonzero residual half only at S2','stage3 drift or D gradient'),*[(f'S2-{n}','paired numerical stability','compensation, divergent sampler') for n in ('200','2k','6k','10k')],('D0','R8 small recall replicates','missing denominators'),('D1','Candidate loss vs overlap errors','Gains and neighboring expansion'),('D2','small thin/contact bias','confounding by cut and source'),('V','fixed 10k shared scoring','ROI or marker mismatch'),('F','CPT and mask effects paired','seed reversal or cancellation'),('R','portable fixed half','weaker minimum seed and fragmentation')]:
 add(s,'OPEN',h,'11 val, subset8 V0 PQ primary, V15 and macro11 required, small common support. Steps 200/2k/6k/10k.',c,'H PH HM PHM; cap historical matched only','internal only, two seeds descriptive','revisit if counterexample')
table(Y/'GPU_MAP.csv',[dict(x,role=jobs[i] if i<7 else 'VAL',pid='pending') for i,x in enumerate(sorted(csv.DictReader((E/'GPU_MAP.csv').open()),key=lambda x:(-int(x['host']),int(x['index']))))])
a=[]
for m in ['H-15','C4-15','M4-15','P4-15','C4-16','P4-16']:
 p=E/'training'/m
 x=read(p/'config.json')
 assert x['source']==sha(E/'source/patched/interfaces.py') and x['generated']==sha(E/'source/patched'/(m+'.py'))
 if m=='H-15':assert x['config']==meta(m)
 w=sha(p/'iteration_10000.pth')
 for k in V:
  r=next(z for z in csv.DictReader((E/'registry.csv').open()) if z['model']==m and z['case']==k)
  assert r['ck']==w and r['score']==sha(E/'score'/f'{m}_{k}.json')
 a.append(dict(model=m,grade='A',sha=w,config=x['config'],source=x['generated'],pair=read(p/'paired10000.json')['whole']))
 print(m,'PASS')
table(Y/'validation/history_comparability.csv',a)
dump(Y/'status/reuse',a)
