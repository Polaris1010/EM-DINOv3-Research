"""One external pair. Fail closed until explicit validation admission."""
from border_gate import R,O,read,mask2,hashlib,models,sys,py
import os
from pathlib import Path
approval=read(O/'admitted.json')
gate=read(O/'gate.json')
assert approval['passed'] and approval['lock_sha']==gate['lock_sha']==hashlib.sha256((R/'bcd_internal_lock.json').read_bytes()).hexdigest()
name,key=sys.argv[1:]
assert name in models and key not in ('muller21_high_c1','jiang25_vol2')
original=R/'external'/name/key/'done.json'
assert original.exists()
baseline=read(original)
out=O/'external'/name/key
if (out/'done.json').exists():sys.exit(0)
out.mkdir(exist_ok=True,parents=True)
code=(R/'predict.py').read_text()
assert hashlib.sha256(code.encode()).hexdigest()=='01975bfb28a448be7a08fcfa2526e80e2da1f67a61109b1942cf1bdae57c1998'
code=code.replace("dest.mkdir(parents=True,exist_ok=True)","dest=out")
pre=code[:code.index('start=time.time()')]
io=code[code.index('sys.path.insert(0,str(front))'):code.index('assert all(pr.shape==shape')]
sys.path.append(str(Path.cwd().parents[3]/'decoder_cavity_inst_20261123'))
exec(pre+io)
assert baseline['thresholds']==lock['thresholds']
import time
start=time.time()
# If no zeros in native crop, both marker and foreground masks coincide exactly.
props=read(Path('rescue20/external22')/('input_'+key)/'props.json')
box=props['bbox_used_for_cropping']
sl=tuple(slice(*v) for v in box[1:])
num=0
for z in range(*box[0]):num+=int(mask2(np.asarray(raw[z]))[sl].sum())
if num==0:
    result=dict(baseline,method='identity:no edge-connected zeros inside crop',zero_count=0)
elif key==py and name=='P0_FG1_BCD_10k' and (O/'baseline_backup96'/'paired.json').exists():
    result=dict(read(O/'baseline_backup96'/'paired.json'),method='paired standby',zero_count=num)
else:
    spill=R/'spill'/name
    if key==py and all((spill/(n+'.bin')).exists() for n in ['full','edge','dist']) and (R/('pyra_'+name+'.log')).read_text().find('native probabilities saved')>=0:
        probs=[np.memmap(spill/(n+'.bin'),mode='c' if n=='full' else 'r',dtype=np.float32,shape=shape) for n in ['full','edge','dist']]
        method='cached native probabilities'
    else:
        probs=main(key,dest)
        method='recomputed same checkpoint, unchanged inference settings'
    for i in range(len(probs[0])):probs[0][i][mask2(np.asarray(raw[i]))]=0
    result=score(probs,lock['thresholds'],name,key,spacing,truth,valid)
    result.update(method=method,zero_count=num)
result.update(original_dice=baseline['Dice3D'],original_pq=baseline['PQ3D'],delta_dice=result['Dice3D']-baseline['Dice3D'],delta_pq=result['PQ3D']-baseline['PQ3D'],wall_s=time.time()-start)
dump(out/'done.json',result)
print(result)
