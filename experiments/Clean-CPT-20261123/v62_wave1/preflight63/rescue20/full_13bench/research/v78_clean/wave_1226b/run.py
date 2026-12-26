import sys,os,json,hashlib,csv,inspect,time,threading
from pathlib import Path
W78=Path(__file__).parent
X=Path(os.environ['r'])
home=Path(os.environ['o'])
from switches import sampling,distance
jobs={'R01':('N2','S0','L1'),'R10':('N2','S1','L0'),'R11':('N2','S1','L1'),'C9':('N2','S1','L1'),'N0':('N0','S1','L1')}
job=sys.argv[1]
arm78,sm,lm=jobs[job]
tag=job+('_FG1_10k' if arm78=='N2' else '_10k')
sys.argv=[str(X/'train77.py'),arm78,tag]
sys.path.insert(0,str(X))
hashes=json.loads((home/'hashes.json').read_text())
for file in (X/'train77.py',X/'cem.py',Path('rescue20/bcd10k_me2_cem/train.py')):
 assert hashlib.sha256(file.read_bytes()).hexdigest()==hashes[str(file)],file
def sampler(cls):
 old=cls.get_indices
 def pick(loader):
  if not hasattr(loader,'v78'):
   keys=list(loader.indices)
   if set(keys)==set(fold['train']):
    assert loader.sampling_probabilities is None
    loader.sampling_probabilities=sampling(keys,sm)
    print('TRAIN',keys,sm,loader.sampling_probabilities,flush=True)
   else:assert set(keys)==set(fold['val']),keys
   loader.v78=True
  return old(loader)
 cls.get_indices=pick
def paired(i,data):
 if sm=='S0':
  assert json.load(open(X/'C0_FG1_10k'/f'pair{i}.json'))==data
 elif i==200:
  peers=[W78/(j+('_FG1_10k' if a=='N2' else '_10k'))/'pair200.json' for j,(a,b,c) in jobs.items() if b==sm]
  end=time.monotonic()+1200
  while not all(x.exists() for x in peers):
   assert time.monotonic()<end,'missing peer'
   threading.Event().wait(5)
  assert all(json.load(open(x))==data for x in peers)
 print('RECEIPT',sm,lm,i,flush=True)
def one(src,a,b):
 assert src.count(a)==1,a
 return src.replace(a,b)
def build(s):
 s=one(s,'out=R/run','out=W78/run')
 if lm=='L1':
  s=one(s,"dist=(ok*F.smooth_l1_loss(p[:,2],y[:,2],reduction='none')).sum()/den","dist=distance(p,y,ok,'L1')")
 assert ('extra=penalty(' in s)==(job=='C9')
 (W78/(tag+'.generated.py')).open('x').write(s)
 return s
src78=(X/'train77.py').read_text()
src78=src78[:src78.index(' if i==200:')]+' paired(i,data)\n'+src78[src78.index("s=Path('rescue20"):]
src78=one(src78,' cls.generate_train_batch=scope',' sampler(cls)\n cls.generate_train_batch=scope')
src78=one(src78,'assert arms[run]==arm','assert arm78==arm and run==tag')
src78=one(src78,'exec(compile(s,','exec(compile(build(s),')
__file__=str(X/'train77.py')
exec(compile(src78,__file__,'exec'))
