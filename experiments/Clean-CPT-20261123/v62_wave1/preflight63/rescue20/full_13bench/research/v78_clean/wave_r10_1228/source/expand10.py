import os,sys,core,shutil,fcntl,time,subprocess,traceback,difflib
from pathlib import Path
actual={'mira-4090-5':'95','mira-4090-4':'94','mira-4090-8':'98'}[os.uname().nodename]
core.host=lambda:actual
from base8 import *
import guard10
S=Y/'source'
W=Y/'locks/expanded'
assign={'95':{'IB-15':0,'IB-16':2,'PIB-15':3}}
m=sys.argv[1]
i=assign[actual][m]
def nv(q):
 return subprocess.check_output(['nvidia-smi','-i',str(i),'--query-'+q,'--format=csv,noheader,nounits'],text=True).strip()
def state(m,stage,**kw):
 dump(Y/'status'/(m+'.json'),dict(job=m,host=actual,index=i,time=time.time(),pid=os.getpid(),stage=stage,session='r10x_'+m,**kw))
def probe():
 uid,mem,name=nv('gpu=uuid,memory.free,name').split(', ')
 assert uid==read(Y/'audit'/('expanded'+actual+'.json'))[i]['uuid'] and '4090' in name
 p=nv('compute-apps=pid')
 ram=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/2**20
 assert not shutil.which('squeue') and not shutil.which('pbsnodes')
 assert 'EM_STAGE2_RMS_CAP' not in os.environ
 return not p and int(mem)>22000 and ram>120 and shutil.disk_usage(Y).free>2**40,dict(uuid=uid,available=mem,other_pid=p,ram=ram)
def device(m):
 global lk
 assert not os.getenv('CUDA_VISIBLE_DEVICES')
 import gpu
 while True:
  ok,x=probe()
  state(m,'WAIT_GPU',**x)
  if ok:
   lk=(W/(x['uuid']+'.lock')).open('a')
   try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:lk.close();time.sleep(50);continue
   time.sleep(6)
   if probe()[0]:break
   lk.close()
  time.sleep(40)
 gpu.uid=x['uuid']
 os.environ['CUDA_VISIBLE_DEVICES']=gpu.uid
 gpu.init()
 assert gpu.torch.cuda.device_count()==1
 prop=gpu.torch.cuda.get_device_properties(0)
 assert str(getattr(prop,'uuid',gpu.uid)).lower().replace('gpu-','')==gpu.uid[4:].lower()
 state(m,'VALIDATE' if path(m).exists() else 'TRAIN',**x)
 return gpu
guard10.device=device
guard10.state=state
def runtime(script):
 text=(S/script).read_text()
 if script=='train10.py':
  line="assert host()==('97' if slot<4 else '99')"
  assert text.count(line)==1
  text=text.replace(line,f"assert host()=='{actual}' and jid=='{m}'")
 return text
for name,sh in read(Y/'status/release3').items():assert sha(S/name)==sh,name
assert read(Y/'audit'/('unit'+actual+'.json'))['status']=='PASS'
for n in ('train10.py','roll10.py'):compile(runtime(n),str(S/n),'exec')
mode=sys.argv[2]
if mode=='check':
 print(m,actual,i,probe())
 assert probe()[0]
 sys.exit()
transfer=W/(m+'.cleared')
assert read(transfer)['state']=='WAIT_GPU' and read(transfer)['target']==actual
if mode=='run':
 assert not path(m).exists() and not (Y/'locks'/('train_'+m)).exists()
 assert reserve('expanded_'+m)
 assert reserve('host_'+actual+'_'+str(i))
 try:
  for name in ('train10.py','roll10.py'):
   code=runtime(name)
   filename=S/(m+'.expanded.'+name)
   filename.open('x').write(code)
   args=[sys.executable,'-Bu',str(S/'expand10.py'),m,name]

   with (Y/'logs'/(m+'_'+name+'.expanded.log')).open('x') as fp:
    proc=subprocess.Popen(args,stdout=fp,stderr=subprocess.STDOUT)
    dump(Y/'status'/(m+'_'+name+'.expanded'),dict(pid=proc.pid,host=actual,index=i,session='r10x_'+m,cmd=args,source=sha(filename),wrapper=sha(S/'expand10.py'),start=time.time()))
    result=proc.wait()
   if result:raise RuntimeError((name,result))
 except Exception:
  dump(Y/'status'/(m+'.failed2'),dict(message=traceback.format_exc(),time=time.time()))
  state(m,'FAILED')
  raise
else:
 assert mode in ('train10.py','roll10.py')
 f=S/(m+'.expanded.'+mode)
 assert runtime(mode)==f.read_text()
 sys.argv=[str(f),m]
 scope=dict(__file__=str(f),__name__='__main__')
 exec(compile(runtime(mode),str(f),'exec'),scope)

