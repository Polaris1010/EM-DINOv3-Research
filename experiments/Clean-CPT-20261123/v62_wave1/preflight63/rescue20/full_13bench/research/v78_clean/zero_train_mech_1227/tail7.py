from infer import *
import traceback
assert host()=='99'
gpu.claim(2);gpu.init()
import torch
assert mem()>180 and (U/'status/E3release').exists()
with torch.inference_mode():
 net=gpu.model('15')
 for k in ['me2-jurkat_val01','me2-podo_val01','me2-macro_val01']:
  j='ABAB';m='15'
  if root(m,k,j).exists():continue
  try:guard(key(m,k,j))
  except FileExistsError:continue
  try:run(net,m,k,j)
  except Exception:
   dump(U/'status'/(key(m,k,j)+'.fail'),dict(reason=traceback.format_exc()))
   raise
