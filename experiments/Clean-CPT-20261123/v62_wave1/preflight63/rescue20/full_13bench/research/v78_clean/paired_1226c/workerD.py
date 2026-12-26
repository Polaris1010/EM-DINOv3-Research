from pathlib import Path
import sys,os,subprocess as sp,fcntl,json,time,threading,shutil,csv,hashlib
root=Path(__file__).parent
z=Path(os.environ['z'])
h=Path(os.environ['h'])
mb=root==Path(os.environ['mb'])
phase,slot=sys.argv[1:]
host=os.uname().nodename
ids={'mira-4090-7':['e7d56fea','29591cdf','794aaaef','5a68cc29'],'mira-4090-4':['bf09d6dc','f28d7a27','810e46d6','71725d2c'],'mira-4090-9':['18abc488','86947634','67d30e25','af3a8aaa']}[host]
if mb:
 keys='c_elegans fly_brain hela_cell glycolytic_muscle lucchi_pp salivary_gland'.split()
 jobs='N0_10k R01_FG1_10k R11_FG1_10k C9_FG1_10k P0_FG1_10k'.split()
else:
 keys=json.load(open(Path(os.environ['r'])/'DATA_MANIFEST.json'))['fold']['val']
 assert len(keys)==11 and all('_val' in k for k in keys)
 keys=sorted(keys,key=lambda k:next((i for i,s in enumerate(['podo','sperm','jurkat','stem'])if s in k),4))
 jobs='P0_FG1_10k C9_S0_FG1_10k R11b_FG1_10k C9_b_FG1_10k'.split()
def paired(j):
 d=(h if mb and not j.startswith('P0') else z)/j
 if not (d/'DONE.json').is_file():return False
 assert json.load(open(d/'DONE.json'))['actual']==10000
 ref={'R11b_FG1_10k':z/'C9_b_FG1_10k','C9_b_FG1_10k':z/'R11b_FG1_10k','C9_S0_FG1_10k':h/'R01_FG1_10k','R01_FG1_10k':h/'R01_FG1_10k'}.get(j,h/'R11_FG1_10k')
 for i in [200,2000,6000,10000]:
  t=f'pair{i}.json'
  if not (ref/t).exists():return False
  assert json.load(open(d/t))==json.load(open(ref/t))
 return True
def mem():
 return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1024**2
def gpu(q):
 return sp.check_output(['nvidia-smi','-i',slot,q,'--format=csv,noheader,nounits'],text=True).strip()
def free():
 return int(gpu('--query-gpu=memory.used'))<500 and not gpu('--query-compute-apps=pid')
def table():
 out=[]
 for k in keys:
  for j in jobs:
   d=root/'val'/(j+'_'+k)
   if not (d/'SCORED').exists():continue
   q=json.load(open(d/'pipeline.json'))['Dcand']
   for a in json.load(open(d/'BCD.json')):
    assert a['model']==j and a['case']==k
    out.append(dict(model=j,case=k,D_median=q[2] if q else 'NA',**{b:a[b] for b in 'raw after volume Dice PQ mSA SQ RQ TP FP FN bgFP merge split'.split()}))
 return out

def attempt(j,k):
 d=root/'val'/(j+'_'+k)
 if phase=='score' and not (d/'READY').exists():return False
 claim=root/'locks'/(phase+'_'+j+'_'+k)
 if not (claim/'delegated_97_99').exists():return False
 claim=claim.with_name('d_'+claim.name)
 if claim.exists() or not paired(j):return False
 if shutil.disk_usage(root).free<3*10**12 or mem()<220:return False
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='0')
 if phase=='forward':
  if not free():return False
  uid=gpu('--query-gpu=uuid')
  assert uid.startswith('GPU-'+ids[int(slot)]+'-')
  lock=(Path(os.environ['r']).parent/(uid+'.lck')).open()
  env.update(CUDA_VISIBLE_DEVICES=uid,GPU_INDEX=slot)
 else:
  lock=(z/'locks'/(host+'.cpu.'+slot)).open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:return False
 if mem()<220 or (phase=='forward' and not free()):return False
 try:claim.mkdir()
 except FileExistsError:return False
 log=root/'logs'/(claim.name+'.log')
 with log.open('x') as out:
  print(time.ctime(),host,slot,j,k,flush=True)
  rc=sp.call(['nice','-n','10',sys.executable,'-Bu',str(root/(phase+'.py')),j,k],env=env,stdout=out,stderr=sp.STDOUT)
 if rc:print('ERROR',claim.name,rc,flush=True)
 return True
print('WAIT',host,slot,phase,len(jobs)*len(keys),flush=True)
deadline=time.time()+36*3600
while time.time()<deadline:
 flag='READY' if phase=='forward' else 'SCORED'
 pending=[(j,k) for k in keys for j in jobs if not (root/'val'/(j+'_'+k)/flag).exists()]
 if not pending:
  if phase=='score':
   rows=table()
   assert len(rows)==len(jobs)*len(keys)*2
   path=root/('mb1D.csv' if mb else 'internalD.csv')
   tmp=path.with_suffix('.'+host+slot+'.tmp')
   with tmp.open('w') as f:
    c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
   try:os.link(tmp,path)
   except FileExistsError:assert path.read_bytes()==tmp.read_bytes()
  print('COMPLETE',flush=True);break
 if phase=='forward' and not free():
  threading.Event().wait(90);continue
 if not any(attempt(j,k) for j,k in pending):threading.Event().wait(45)

