from core import *
import subprocess
assert not os.environ.get('CUDA_VISIBLE_DEVICES')
plans=read('audit/inference_plan.json')
entries=[]
for mode,k in plans['order']:
 for x in ([t['image_id'] for t in tab('audit/tem_infer.csv')] if k=='tem' else [k]):
  f=Path('pred')/mode/(x+'.json');v=read(f)
  assert v['weight']==read('s0_mitonet_param_diff.json')['weight_sha'] and v['script']==plans['sha'] and v['device']==read('resources/98_b.json')['gpu'][0]['uuid']
  entries+=[(f,sha(f)),(f.with_suffix('.npy'),v['hash'])]
  for s in v.get('probs',{}).values():entries.append((f.parent/s['path'],s['sha']))
assert len(entries)==836 and len(set(a for a,b in entries))==836
assert set(p for p in Path('pred').rglob('*') if p.is_file())==set(p for p,h in entries)
Path('audit/prediction_sha.txt').write_text(''.join(h+'  '+str(f)+'\n' for f,h in entries))
subprocess.run(['sha256sum','--quiet','-c','audit/prediction_sha.txt'],check=True)
save('audit/pred_validated.json',dict(count=len(entries),validated=time.ctime(),size=sum(f.stat().st_size for f,h in entries),sha=sha('audit/prediction_sha.txt')))
print('PASS',len(entries))
