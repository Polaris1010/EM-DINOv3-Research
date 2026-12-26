import sys,os,json,hashlib
from pathlib import Path
home=Path(__file__).parent
X=Path(os.environ['r'])
trial,key=sys.argv[1:]
assert trial in ('R01_FG1_10k','R10_FG1_10k','R11_FG1_10k','N0_10k','C9_FG1_10k')
assert key in json.load(open(X/'DATA_MANIFEST.json'))['fold']['val'] and '_val' in key
dest=home/'val'/(trial+'_'+key)
if (dest/'READY').exists():sys.exit(0)
dest.mkdir()
script=Path(os.environ['f']).parent/'benchmark/v77_official_me2_cem/self_retry1.py'
sys.path.insert(0,str(script.parent))
__file__=str(script)
sys.argv=[str(script),trial,key,str(dest)]
code=script.read_text().split("if internal:\n out=X/trial/'grid'")[0]
assert code.count("arm=str(X/trial)")==1
code=code.replace("arm=str(X/trial)","arm=str(home/trial)")
exec(compile(code,str(script),'exec'))
assert internal and len(arr)==3
for i,a in enumerate(arr):
 assert np.isfinite(a).all() and a.shape==raw.shape
 np.save(dest/f'{i}.npy',a)
tmp=dest/'READY.tmp'
tmp.write_text(json.dumps(dict(cost=cost,model=trial,case=key,code=hashlib.sha256(code.encode()).hexdigest(),checkpoint=hashlib.sha256((home/trial/'iteration_10000.pth').read_bytes()).hexdigest())))
tmp.replace(dest/'READY')
print('READY',trial,key,cost)

