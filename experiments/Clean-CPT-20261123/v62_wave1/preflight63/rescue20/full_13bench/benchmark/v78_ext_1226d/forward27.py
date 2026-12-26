from data78 import *
trial,key=sys.argv[1:]
assert trial in models[:-1] and key in ts.case
home=Path(os.environ['z' if trial.startswith('P0_') else 'h'])
dest=path(trial,key)
dest.mkdir()
rawdir=Path.cwd()/'rescue20/bcd10k'
assert key==ts.pyra and ts.spacing(key)==[30,8,8]
st=(rawdir/'pyra_stream.py').read_text().split("exec(compile(code")[0].replace("wd=R/'spill'/sys.argv[1]","wd=dest/'spill'")
ns=dict(__file__=str(rawdir/'pyra_stream.py'),dest=dest,np=np)
exec(st,ns)
globals().update({x:ns[x] for x in ('ensure','spill','newfile','available','wd','code')})
exec(code.split('name,key=sys.argv')[0])
step=10000
internal=False
core=code[code.index('def prepare():'):code.index('start=time.time()\nprobs=')].replace('arm=str(R/trial)','arm=str(home/trial)')
assert 'arm=str(home/trial)' in core
exec(core)
if key!=ts.pyra:
 def prepare():
  root=Path(os.environ['t'])/'prep'/key
  assert (root/'READY').exists()
  return np.load(root/'x.npy',mmap_mode='r'),read(root/'props.json')
original_ensure=ensure
def ensure(n):original_ensure(max(n,150))
start=time.time()
arr=main(key,dest)
from border_gate import mask2
raw78=ts.load24(key,'image')
assert arr[0].shape==raw78.shape
for x,y in zip(raw78,arr[0]):y[mask2(x)]=0
for i,a in enumerate(arr):
 assert a.shape==raw78.shape and all(np.isfinite(s).all() for s in a)
 np.save(dest/f'{i}.npy',a)
from data78 import save
save(dest/'READY',dict(model=trial,case=key,cost=dict(seconds=time.time()-start,peak_gpu=torch.cuda.max_memory_reserved()/2**30),checkpoint=hashlib.sha256((home/trial/'iteration_10000.pth').read_bytes()).hexdigest()))
print('READY',trial,key)
