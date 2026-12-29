import seed16order,torch,os,json,hashlib
from pathlib import Path
assert not os.environ.get('CUDA_VISIBLE_DEVICES')
torch.set_num_threads(2)
key,_=seed16order.bind('IB-16')
import cem10
def digest(v):return hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
Q=Path(os.environ['b'])
w=Path(os.environ['w'])
records=[]
steps=[4,8,12,100,200,2000,6000,10000]
with (Q/'training/H-16/trace.jsonl').open() as f:
 for i,line in enumerate(f,1):
  if i not in steps:continue
  t=json.loads(line)
  batch=dict(data=torch.empty((2,1,80,160,192)),target=[torch.empty((2,2,80//(2**j),160//(2**j),192//(2**j)),dtype=torch.int16) for j in range(5)])
  ret=cem10.batch(i//4-1,batch)
  assert list(ret['keys'])==t['source']
  assert digest(ret['data'])==t['data_sha']
  results=[digest(x[:,:1])==a for x,a in zip(ret['target'],t['target'])]
  print(i,'image PASS','targets',results,flush=True)
  records.append(dict(step=i,data_sha=t['data_sha'],target_matches=results))
  if not all(results):
   print('check dtype, shape')
   for dtype in [torch.float32,torch.int32,torch.int64]:
    print(dtype,[digest(x[:,:1].to(dtype))==a for x,a in zip(ret['target'],t['target'])])
   break
assert len(records)==len(steps) and all(all(x['target_matches']) for x in records)
dst=w/'audit/cem16_cpu_dry.json'
tmp=dst.with_suffix('.temp')
tmp.write_text(json.dumps(dict(order=key,samples=records)))
tmp.replace(dst)

