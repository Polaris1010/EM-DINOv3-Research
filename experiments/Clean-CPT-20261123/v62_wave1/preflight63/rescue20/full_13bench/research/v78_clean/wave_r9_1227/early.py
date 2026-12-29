from record8 import *
q=Y/'attribution/R8_gt_transitions.csv'
assert sum(1 for _ in q.open())==6695
add('D0','PASS','R8 six-source small recall difference replicates',dict(sha=sha(q),macro=[.636963,.570020],pooled=[622,666],n=894),'Macro 1 loss out of 2 has high leverage; Stem net +43/678. Do not label small-object harm globally.','whole-volume matching, compare pooled and omit Macro','High on protocol not causal generalization','report both denominators')
gpu=list(csv.DictReader((Y/'GPU_MAP.csv').open()))
for x in gpu:
 if x['role']=='VAL':x['pid']='2940048 relay'
 else:
  s=read(Y/'status'/(x['role']+'.launch'))
  assert x['uuid']==s['uuid']
  x['pid']=s['pid']
table(Y/'GPU_MAP.csv',gpu)
for m in jobs:
 cfg=read(path(m)/'config.json')
 assert cfg['config']==meta(m) and cfg['generated']==sha(Y/'source/patched'/(m+'.py'))
 assert sha(Y/'source/patched/interfaces.py')==cfg['source']
import difflib
edits=[]
for k1,k2 in [('drive8.py','drive9.py'),('base8.py','base8.py'),('fix8.py','fix8.py'),('v8.py','v9.py'),('source/patched/H-15.py','source/patched/H-16.py')]:
 edits.extend(difflib.unified_diff((E/k1).read_text().splitlines(True),(Y/k2).read_text().splitlines(True),k1,k2))
(Y/'source/R9.patch').write_text(''.join(edits))
print('Protocol and source OK')
