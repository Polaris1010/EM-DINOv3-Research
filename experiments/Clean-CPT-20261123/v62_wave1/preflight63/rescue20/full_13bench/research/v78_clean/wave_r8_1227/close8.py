from record8 import *
def rows(p):return list(csv.DictReader(p.open()))
L=Y/'validation';A=Y/'abba';G=Y/'geometry';T8=Y/'training'
r=rows(L/'per_case.csv')
assert {(x['model'],x['case'],x['volume']) for x in r}==set(itertools.product(jobs,V,['V0','V15'])) and len(r)==154
f=rows(Y/'registry.csv')
assert len(set(x['key'] for x in f))==77
for x in f:
 m=x['model'];k=x['case']
 assert x['score']==sha(scorefile(m,k))
 a=read(rel(m,k)/'ready')
 assert a['amp']==1 and len(a['sha'])==3
 assert len({i['marker'] for i in r if (i['model'],i['case'])==(m,k)})==1
p=rows(T8/'paired_hashes.csv')
for step in (200,2000,6000,10000):
 for seed in ['15','16']:
  l=[x for x in p if x['model'].endswith(seed) and int(x['step'])==step]
  assert len(l)==(5 if seed=='15' else 2) and len({x['whole'] for x in l})==1
assert len(rows(A/'abba_stride4_results.csv'))==24 and len(rows(G/'oracle_comparison.csv'))==132
assert len(rows(T8/'window_dynamics.csv'))==1848
for n in [8,11]:
 for x in rows(L/f'macro{n}.csv'):
  a=rows(L/'aligned_history.csv') if x['model'].startswith('orig') else r
  s=[y for y in a if x['model']==y['model'] and y['volume']==x['volume']]
  for field in ['PQ','mSA','Dice','shared','recall']:
   val=sum(float(t[field])/(4 if n==8 and 'pyra' in t['case'] else 1) for t in s)/n
   assert abs(val-float(x[field]))<1e-10
def ev(p):return [str(p.relative_to(Y)),sha(p)]
add('G','PASS','Shared physical distance can suppress small cores',ev(G/'oracle_comparison.csv'),'11/1914 D failures all Stem. Cropping confounds 1433. Physical oracle loses PQ.','G1 and G2 have identical seed sets','geometry only, high confidence','keep normalized center separate; require matched intervention')
add('A','INCONCLUSIVE','ABBA helps beyond alternation',ev(A/'paired.csv'),'A3 wins only Mossy vs A2. Stage3 subsamples ABAB.','A0 A1 A2 and original reader','12 keys, real exposure, sequence evidence weak','defer sequence-specific training')
add('V','PASS','RMS cap improves C0 repeatability',ev(L/'paired_effects.csv'),'P4 worse vs historical P, seed16 small recall falls, only two seeds','H competitive, M paired, P4 and C4 both seeds','development only, moderate confidence','reverse if same-cost simple baseline reproduces advantage')
add('D','REVISE','EM pretraining signal after controlling RMS',ev(L/'macro8.csv'),'P4 can be harmed, 100% late saturation, M4 strongest single run','CPT V0 +4.957pp. H within 0.32pp of C4','recipe-specific transfer, not general superiority','prioritize paired representation transfer with fixed half control, no automatic training')
add('S1','REVISE','archive parity',ev(Y/'source/source_diff.patch'),'User ZIP unavailable, historical remote HEAD unavailable','actual run code and specified formula tested','implementation only','verify archive before full signoff')
ids=[2850322,2850325,2850328,2849623,961651,961654,961658,961661]
table(Y/'audit/launch.csv',[dict(**x,pid=p) for x,p in zip(rows(Y/'GPU_MAP.csv'),ids)])
files=[Y/name for name in ['protocol.json','drive8.py','scores8.py','v8.py','geom8.py','phase8.py','s1.py','source/patched/interfaces.py','registry.csv','audit/inputs.csv','audit/stage_reviews.jsonl','training/paired_hashes.csv','validation/macro8.csv','validation/macro11.csv']]
for m in jobs:
 files.extend([Y/'source/patched'/(m+ext) for ext in ('.py','.generator.py')]+[path(m)/'config.json',path(m)/'trace.jsonl'])
table(Y/'audit/sha256.csv',[dict(file=str(x.relative_to(Y)),sha=sha(x)) for x in files])
print('PASS COUNTS')
