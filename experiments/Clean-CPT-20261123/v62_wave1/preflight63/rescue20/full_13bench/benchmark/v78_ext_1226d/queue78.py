from data78 import *
import fcntl,subprocess as sp,threading,shutil
phase,slot=sys.argv[1:]
host=os.uname().nodename
z=Path(os.environ['z'])
h=Path(os.environ['h'])
ids={'mira-4090-7':['e7d56fea','29591cdf','794aaaef','5a68cc29'],'mira-4090-9':['18abc488','86947634','67d30e25','af3a8aaa']}[host]
def gpu(q):return sp.check_output(['nvidia-smi','-i',slot,q,'--format=csv,noheader,nounits'],text=True).strip()
def free():return int(gpu('--query-gpu=memory.used'))<500 and not gpu('--query-compute-apps=pid')
def mem():return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1024**2
def ready(j):
 if j=='APG':return True
 d=(z if j.startswith('P0') else h)/j
 if not (d/'DONE.json').exists():return False
 assert json.load(open(d/'DONE.json'))['actual']==10000
 if j.startswith('P0'):
  assert all(json.load(open(d/f'pair{i}.json'))==json.load(open(h/'R11_FG1_10k'/f'pair{i}.json')) for i in (200,2000,6000,10000))
 return True
def attempt(j,k):
 dest=path(j,k)
 claim=Y/'locks'/('score_' if phase=='score' else 'infer_')
 claim=claim.with_name(claim.name+j+'_'+k)
 if claim.exists() or not ready(j):return False
 if phase=='score' and not (dest/'READY').exists():return False
 if phase!='score' and dest.exists():return False
 if shutil.disk_usage(Y).free<3e12 or mem()<240:return False
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='0')
 if phase!='score':
  if not free():return False
  uid=gpu('--query-gpu=uuid')
  assert uid.startswith('GPU-'+ids[int(slot)]+'-')
  lock=(Path(os.environ['r']).parent/(uid+'.lck')).open()
  env.update(CUDA_VISIBLE_DEVICES=uid,GPU_INDEX=slot)
 else:lock=(z/'locks'/(host+'.cpu.'+slot)).open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:return False
 if mem()<240 or (phase!='score' and not free()):return False
 try:claim.mkdir()
 except FileExistsError:return False
 with (Y/'logs'/(claim.name+'.log')).open('x') as log:
  def run(exe,script):
   print(time.ctime(),host,slot,j,k,script,flush=True)
   return sp.call(['nice','-n','10',exe,'-Bu',Y/script,j,k],env=env,stdout=log,stderr=sp.STDOUT)
  if phase=='score':rc=run(sys.executable,'score78.py')
  elif j=='APG':rc=run(sys.executable,'data78.py') or run(os.environ['ms'],'official.py')
  else:rc=run(sys.executable,'meforward.py')
 if rc:print('ERROR',claim.name,rc,flush=True)
 return True
pairs=[(j,k) for j in models for k in keys if (j=='APG' or k not in mb78.M) and (phase=='score' or (phase=='apg')==(j=='APG'))]
print('START',phase,slot,len(pairs))
deadline=time.time()+48*3600
while time.time()<deadline:
 flag='SCORED' if phase=='score' else 'READY'
 todo=[(j,k) for j,k in pairs if not (path(j,k)/flag).exists()]
 if not todo:print('COMPLETE');break
 if phase!='score' and not free():threading.Event().wait(45);continue
 if not any(attempt(j,k) for j,k in todo):threading.Event().wait(35)
