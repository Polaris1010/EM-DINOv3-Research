from data78 import *
import fcntl,subprocess as sp,threading,shutil
host=os.uname().nodename
prefix={'mira-4090-7':['e7d56fea','29591cdf','794aaaef','5a68cc29'],'mira-4090-9':['18abc488','86947634','67d30e25','af3a8aaa']}[host]
z=Path(os.environ['z'])
def available():return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1024**2
def gpu(i,q):return sp.check_output(['nvidia-smi','-i',str(i),q,'--format=csv,noheader,nounits'],text=True).strip()
def free(i):return int(gpu(i,'--query-gpu=memory.used'))<500 and not gpu(i,'--query-compute-apps=pid')
def grab(p):
 f=p.open('a')
 fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 return f
def attempt(j,i):
 if available()<438 or not free(i) or shutil.disk_usage(Y).free<3e12:return False
 uid=gpu(i,'--query-gpu=uuid')
 assert uid.startswith('GPU-'+prefix[i]+'-')
 try:
  locks=[grab(z/'locks'/(host+'.cpu.'+str(k))) for k in (0,1)]
  locks.append(grab(Path(os.environ['r']).parent/(uid+'.lck')))
 except BlockingIOError:return False
 if available()<438 or not free(i):return False
 claim=Y/'locks'/('pyra_'+j)
 try:claim.mkdir()
 except FileExistsError:return False
 env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=uid)
 with (Y/'logs'/('pyra_'+j+'.log')).open('x') as out:
  for file in ['pyrafwd.py','score78.py']:
   print(time.ctime(),host,uid,j,file,flush=True)
   if file=='score78.py':
    if available()<400:print('insufficient RAM, deferred scoring');return True
    env['CUDA_VISIBLE_DEVICES']=''
   if sp.call(['nice','-n','12',sys.executable,'-Bu',Y/file,j,ts.pyra],env=env,stdout=out,stderr=sp.STDOUT):
    print('ERROR',j,file);return True
 return True
print('WAIT all 16 per model and resources')
for _ in range(3000):
 todo=[j for j in models[:-1] if not (Y/'locks'/('pyra_'+j)).exists()]
 if not todo:break
 if all((path(j,k)/'SCORED').exists() for j in models for k in keys) and len(list((z/'val').glob('*/SCORED')))==44:
  if any(attempt(j,i) for j in todo for i in range(4)):continue
 threading.Event().wait(90)
