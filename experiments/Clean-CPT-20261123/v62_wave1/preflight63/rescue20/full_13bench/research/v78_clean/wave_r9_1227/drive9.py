from fix8 import *
from collections import deque
import types,threading
jid=sys.argv[1]
assert jid in jobs and (Y/'status/data_ok').is_file() and (Y/'status/s1_ok').is_file()
slot=jobs.index(jid)
assert host()==('99' if slot<4 else '97')
gpu8=claim(slot%4);gpu8.U=Y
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
 anchor=Path(os.environ['e'])/'training'/('H-15' if jid.endswith('15') else 'C4-16')/file
 assert rec==read(anchor),(jid,i,rec,read(anchor))
 print('PAIR8',rec,flush=True)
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
  def step(opt,args,kwargs):t.last8=stats8(t) if t.n%13==0 or t.n+1 in marks else None
  t.optimizer.register_step_pre_hook(step)
  assert all((a.weight==0).all() and (a.bias==0).all() for a in t.network.fusion.out)
  assert (t.network.fusion.gates==1).all()
  dump(out/'config.json',dict(config=spec,opt=conf,source=sha(Y/'source/patched/interfaces.py'),modules={n:getattr(sys.modules.get(n),'__file__',None) for n in ['interfaces','real_fusion','alignment','fusion_check','switches','pyra','cem']},generated=sha(Y/'source/patched'/(jid+'.py'))))
mask8=False
def edit8(s):
 s=one(s,'out=W78/run','out=modeldir')
 s=one(s,'self.mode_seg=',"aug8.append(capture8(params))\n    self.mode_seg=")
 s=one(s,'        res=super().train_step(batch)',"""        record8(self,batch,sample)
        res=super().train_step(batch)
        sample.update(dynamics=self.last8,rawD=sum(self.loss.raw8)/sum(2**(-j) for j in range(len(self.loss.raw8))),Dout=self.loss.zero8)
        if mask8:assert self.loss.zero8 and max(self.loss.zero8)==0 and self.loss.parts[2]==0
        mask_end8()
        """.rstrip())
 s=one(s,"dist=distance(p,y,ok,'L1')","""dist=distance(p,y,ok,'L1')
                if hasattr(self,'raw8') and l.requires_grad:
                    self.raw8.append(w*dist.detach().item())
                    if mask8:
                        dist=dist*0.
                        l.register_hook(lambda g:self.zero8.append(float(g[:,2].abs().max())))""")
 s=one(s,'        valid.append','        aug8.clear();crop8.clear()\n        valid.append')
 s=one(s,"            (out/f'step", """            snapshot9(self)
            dump(out/f'config{self.n}.json',spec)
            (out/f'step""")
 (Y/'source/patched'/(jid+'.py')).open('x').write(s)
 return s
def mask_end8():
 global mask8
 mask8=False
def snapshot9(t):
 import random
 assert 'EM_STAGE2_RMS_CAP' not in os.environ
 torch.save(dict(config=spec,step=t.n,epoch=t.current_epoch,cem=t.n//4,py=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),scheduler=dict(formula='0.005*(1+cos(pi*i/9999))',index=t.n,epoch_state=t.lr_scheduler.state_dict() if hasattr(t.lr_scheduler,'state_dict') else vars(t.lr_scheduler).get('ctr')),lr=t.optimizer.param_groups[0]['lr'],next_index=t.n,trace=sha(out/'trace.jsonl')),out/f'rng_{t.n}.pt')
launcher=(Z/'run.py').read_text()
launcher=launcher[:launcher.index('jobs=')]+"""job='R11b' if is16 else 'P0'
arm78='N1' if jid.startswith('P') else 'N2'
sm,lm='S1','L1'
tag=jid+'_FG1_10k'
"""+launcher[launcher.index('sys.argv=[str(X'):]
launcher=launcher[:launcher.index('def paired(')]+'paired=paired8\n'+launcher[launcher.index('def one('):]
launcher=launcher[:launcher.index(' (W78/(tag')]+''' return edit8(s)
'''+launcher[launcher.index('src78='):]
launcher=launcher.replace("s=s", "s=s")
launcher=launcher.replace("__file__=str(X/'train77.py')", """src78=one(src78,' scope=dict(vars(mod),guarded=guarded)',' global inner8\\n inner8=guarded\\n scope=dict(vars(mod),guarded=getbox8)')
(Y/'source/patched'/(jid+'.generator.py')).open('x').write(src78)
__file__=str(X/'train77.py')""")
exec(compile(launcher,str(Z/'run.py'),'exec'))
