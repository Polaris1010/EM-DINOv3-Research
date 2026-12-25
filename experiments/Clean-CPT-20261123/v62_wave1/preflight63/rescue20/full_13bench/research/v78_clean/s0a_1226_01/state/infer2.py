from pathlib import Path
import sys,os,csv,json,time
home=Path(os.environ['o'])
from audit import models as trials,V,sha
trial,key=sys.argv[1:]
assert trial in trials and key in V
receipt=next(t for t in csv.DictReader(open(home/'identities.csv')) if t['model']==trial)
script=Path(os.environ['b'])/'self_retry1.py'
sys.path.insert(0,str(script.parent))
__file__=str(script)
dst=home/(trial+'_'+key)
dst.mkdir()
sys.argv=[str(script),trial,key,str(dst)]
def stats(a):
 return [float(a.min()),float(a.max()),float(a.mean()),float(a.std()),int((~np.isfinite(a)).sum())]
samples=[]
def snap(name,a):
 samples.append([name,str(a[0].dtype),[stats(x) for x in a],np.percentile(a[2].ravel()[::53],[1,10,50,90,95,99,99.9]).tolist()])
code=script.read_text().split("if internal:\n out=X/trial/'grid'")[0]
code=code.replace('exec(core24)',"""core24=core24.replace('assert y.shape','if i==0:snap("first_logits",y[0].float().cpu().numpy());snap("first_sigmoid",y[0].float().sigmoid().cpu().numpy())\\n        assert y.shape').replace('del count','print("weights",float(count.min()),float(count.max()));snap("stitched_logits",sums);del count').replace('return full,edge,dist','snap("native",(full,edge,dist));return full,edge,dist')
exec(core24)""")
exec(compile(code,str(script),'exec'))
assert internal and all(np.isfinite(i).all() for i in arr)
for i,a0 in enumerate(arr):np.save(dst/f'{i}.npy',a0)
(dst/'READY').write_text(json.dumps(dict(cost=cost,samples=samples,sha256=receipt['weights'],case=key,model=trial)))
print('READY',dst,cost)

