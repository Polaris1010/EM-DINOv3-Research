from pathlib import Path
import os,sys,hashlib,json,importlib,time
import numpy as np
S=Path(os.environ['w'])/'source'
A=S.parent/'audit'
Q=Path(os.environ['b'])
def bind(m):
 assert m in ('HN-16','IB-16','PIB-16','ZIB-16')
 import cem10
 state=np.random.get_state()
 cem10.rng=np.random.default_rng(20261016)
 cem10.order=cem10.rng.permutation(len(cem10.items))[:5000]
 seq=['/'.join(cem10.items[i]) for i in cem10.order]
 assert np.array_equal(state[1],np.random.get_state()[1])
 key=hashlib.sha256(json.dumps(seq).encode()).hexdigest()
 if __name__!='__main__':
  meta=json.loads((A/'cem16_recheck.json').read_text())
  assert meta['key']==key and meta['cem10']==hashlib.sha256((S/'cem10.py').read_bytes()).hexdigest()
  print('CEM16 verified',m,key)
 return key,seq
if __name__=='__main__':
 key,seq=bind('HN-16')
 res={}
 for m in ['H-16','PH-16','HM-16','PHM-16']:
  ref=[]
  with (Q/'training'/m/'trace.jsonl').open() as f:
   for i,line in enumerate(f,1):
    r=json.loads(line)
    assert i==r['update']==r['actual'] and (r['domain']=='cem')==(i%4==0)
    if i%4==0:ref.extend(r['source'])
  assert len(ref)==5000 and ref==seq and i==10000
  print(m,'PASS',len(ref))
  res[m]=len(ref)
 p=A/'cem16_recheck.json'
 tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(dict(key=key,arms=res,cem10=hashlib.sha256((S/'cem10.py').read_bytes()).hexdigest(),tested=time.time())))
 tmp.replace(p)

