import time,json,os,math,hashlib
from base8 import *
q=Y/'status/HN-16.json'
s=read(q)
if s['stage']=='WAIT_GPU' and s['host']=='97' and read(Y/'locks/expanded/HN-16.cleared')['old']==s:
 assert not path('HN-16').exists() and not (Y/'locks/train_HN-16').exists()
 dump(q,dict(job='HN-16',host='99',index=1,pid=None,time=time.time(),stage='BLOCKED_APPROVAL',session=None,reason='first launch not executed'))
rows=[]
for m in jobs:
 s=read(Y/'status'/(m+'.json'))
 fail=s['stage'] in ('FAILED','BLOCKED_APPROVAL')
 rows.append(dict(job=m,host=s['host'],index=s['index'],pid=None if fail else s['pid'],uuid=s.get('uuid'),stage=s['stage'],session=None if fail else s.get('session','r10c_'+m),at=time.time()))
table(Y/'audit/current_allocation.csv',rows)
for sd in ('15','16'):
 group={m:[json.loads(l) for l in (path(m)/'trace.jsonl').open() if l.endswith('\n')] for m in jobs if m.endswith(sd) and read(Y/'status'/(m+'.json'))['stage']=='TRAIN' and (path(m)/'trace.jsonl').is_file()}
 if not group:continue
 n=min(map(len,group.values()))
 seedref='PH-15' if sd=='15' else 'H-16'
 with (Path(os.environ['b'])/'training'/seedref/'trace.jsonl').open() as f:
  for i in range(n):
   a=json.loads(next(f))
   assert len({t[i]['idsha'] for t in group.values()})==1
   for m,t in group.items():
    assert all(a[k]==t[i][k] for k in ['source','crop','aug','data_sha','target','lr','actual','update']),(m,i)
    assert all(math.isfinite(t[i][k]) for k in ['L_B','L_C','L_D','global_preclip'])
 print(sd,n,list(group),'PASS',seedref)
 dump(Y/'audit'/('allocation_prefix_'+sd+'.json'),dict(at=time.time(),n=n,models=list(group),reference=seedref,passed=True))

