from pathlib import Path
import os,sys,hashlib
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder))
target=folder/'external'/'P0_FG1_BCD_10k'/'me2-pyra_test01'/'done.json'
assert not target.exists() and os.uname().nodename=='mira-4090-6'
code=(folder/'predict.py').read_text()
assert hashlib.sha256(code.encode()).hexdigest()=='01975bfb28a448be7a08fcfa2526e80e2da1f67a61109b1942cf1bdae57c1998'
code=code.replace("dest.mkdir(parents=True,exist_ok=True)","dest=R/'border_prews'/'baseline_backup96';dest.mkdir(parents=True,exist_ok=False)")
exec(compile(code,'predict.py','exec'))
try:os.link(dest/'done.json',target)
except FileExistsError:print('Original already finished; retained separate result')
print('Baseline complete',flush=True)
if (R/'border_prews'/'admitted.json').exists():
    from border_gate import mask2
    dif=0
    for i in range(len(probs[0])):
        zmask=mask2(raw[i])
        dif+=int(np.count_nonzero(probs[0][i][zmask]>0.5))
        probs[0][i][zmask]=0.
    if dif:
        res=score(probs,lock['thresholds'],name,key,spacing,truth,valid)
    else:res=dict(row)
    dump(dest/'paired.json',dict(res,changed_voxels=dif))
