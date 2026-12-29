from fix8 import *
from collections import deque
import types,threading
jid=sys.argv[1]
assert jid in jobs and (Y/'status/data_ok').is_file() and (Y/'status/s1_ok').is_file()
slot=jobs.index(jid)
assert host()==('97' if slot<4 else '99')
import guard10;gpu8=guard10.device(jid);gpu8.U=Y
import torch,real_fusion,interfaces
apply(jid,True)
assert sha(Y/'source/patched/interfaces.py')==read(Y/'status/s1_ok')['sha']
assert reserve('train_'+jid)
assert (Y/'status/release').exists()
spec=meta(jid)
is16=jid.endswith('16')
modeldir=path(jid)
assert not modeldir.exists()
marks=(200,2000,6000,10000)
aug8=[];crop8=[]
def capture8(obj):
 if torch.is_tensor(obj):return [list(obj.shape),str(obj.dtype),hashlib.sha256(obj.detach().cpu().numpy().tobytes()).hexdigest()]
 if isinstance(obj,np.ndarray):return [obj.shape,hashlib.sha256(obj.tobytes()).hexdigest()]
 if isinstance(obj,(tuple,list)):return list(map(capture8,obj))
 if isinstance(obj,dict):return {str(i):capture8(t) for i,t in obj.items()}
 return str(obj)
def getbox8(loader,k,shape,force,props,seg):
 a,b=inner8(loader,k,shape,force,props,seg)
 crop8.append([str(k),bool(force),list(map(int,a)),list(map(int,b))])
 return a,b
def rawhook8(f):
 assert not f.training or f.r8record
def stats8(t):
 f=t.network.fusion
 values=torch.stack(f.r8stats).cpu().numpy()
 assert np.isfinite(values).all()
 def params(layers):
  return torch.stack([torch.stack((p.weight.detach().norm(),p.weight.grad.detach().norm())) for p in layers]).cpu().tolist()
 out8=dict(reduce_shared=params(f.reduce),out=params(f.out),gates=f.gates.detach().tolist(),grad=f.gates.grad.tolist(),stage=values.tolist(),pre_step=t.n,sec=time.time()-start)
 if spec['cap']:
  assert (values[0,:,5]<=spec['cap']*np.maximum(values[0,:,1],1e-8)+1e-5).all()
 assert np.array_equal(values[0,:,2:4]*.5,values[0,:,4:6])
 assert np.array_equal(values[1,:,2:4],values[1,:,4:6])
 return out8
def paired8(i,data):
 ini=trainer.finit
 lo=0 if i==200 else marks[marks.index(i)-1]
 def pair(l):
  return hashlib.sha256(json.dumps([(w['data_sha'],w['source'],w['target'],w['lr'],w['aug'],w['crop'],w['update']) for w in l],sort_keys=True).encode()).hexdigest()
 rec=dict(**data,initfusion=ini,whole=pair(log),interval=pair(log[lo:]),labels=hashlib.sha256(json.dumps([w['target'] for w in log]).encode()).hexdigest())
 file=f'paired{i}.json'
 dump(out/file,rec)
 anchor=Path(os.environ['b'])/'training'/('PH-15' if jid.endswith('15') else 'H-16')/file
 assert rec==read(anchor),(jid,i,rec,read(anchor))
 idhash=hashlib.sha256(''.join(q['idsha'] for q in log).encode()).hexdigest()
 dump(out/f'ids{i}.json',idhash)
 for other in jobs:
  pth=Y/'training'/other/f'ids{i}.json'
  if other.endswith(jid[-2:]) and pth.exists():assert read(pth)==idhash
 print('PAIR10',rec,flush=True)
 for name in jobs:
  if name.endswith(jid[-2:]):
   other=Y/'training'/name/file
   if other.exists():assert read(other)==rec,(name,i)
def record8(t,batch,sample):
 global mask8
 mask8=spec['mask'] and sample['domain']=='cem'
 sample['crop']=crop8.copy()
 sample['aug']=aug8.copy()
 crop8.clear();aug8.clear()
 t.loss.raw8=[];t.loss.zero8=[]
 if t.n==0:
  opts=t.optimizer.param_groups
  conf=[{k:v[k] for k in ['lr','momentum','weight_decay','nesterov']} for v in opts]
  print('OPT',conf)
  assert all(v==dict(lr=.01,momentum=.99,weight_decay=3e-5,nesterov=True) for v in conf)
  def step(opt,args,kwargs):t.last8=stats8(t) if (t.n+1)%20==0 or t.n+1 in marks else None
  t.optimizer.register_step_pre_hook(step)
  assert all((a.weight==0).all() and (a.bias==0).all() for a in t.network.fusion.out)
  assert (t.network.fusion.gates==1).all()
  dump(out/'config.json',dict(config=spec,opt=conf,source=sha(Y/'source/patched/interfaces.py'),modules={n:getattr(sys.modules.get(n),'__file__',None) for n in ['interfaces','real_fusion','alignment','fusion_check','switches','pyra','cem']},generated=sha(Y/'source/patched'/(jid+'.py'))))
mask8=False
def mask_end8():
 global mask8
 mask8=False
def snapshot9(t):
 import random
 assert 'EM_STAGE2_RMS_CAP' not in os.environ
 torch.save(dict(config=spec,step=t.n,epoch=t.current_epoch,cem=t.n//4,py=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),scheduler=dict(formula='0.005*(1+cos(pi*i/9999))',index=t.n,epoch_state=t.lr_scheduler.state_dict() if hasattr(t.lr_scheduler,'state_dict') else vars(t.lr_scheduler).get('ctr')),lr=t.optimizer.param_groups[0]['lr'],next_index=t.n,trace=sha(out/'trace.jsonl')),out/f'rng_{t.n}.pt')

from switches import sampling,distance
import cem10 as cem,hashlib
X=R
tag=jid+'_FG1_10k'
arm78='N1' if jid.startswith('P') else 'N2'
sys.argv=[str(X/'train77.py'),arm78,tag]
sys.path.insert(0,str(X))
sm='S1'
def vitsha(v):
 h=hashlib.sha256()
 for n,vv in v.named_parameters():
  assert not vv.requires_grad
  h.update(n.encode());h.update(vv.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
 return h.hexdigest()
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

paired=paired8
__file__=str(X/'train77.py')
for pp in (Y/'source/loader10.py',Y/'source/patched'/(jid+'.py')):
 exec(compile(pp.read_text(),str(pp),'exec'))
