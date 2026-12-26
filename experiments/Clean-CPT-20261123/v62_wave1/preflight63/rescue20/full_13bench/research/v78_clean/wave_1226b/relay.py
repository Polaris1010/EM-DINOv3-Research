import os,sys,time,subprocess,json,shutil,fcntl,threading,csv,hashlib
from pathlib import Path
w=Path(__file__).parent
r=Path(os.environ['r'])
o=Path(os.environ['o'])
stage=sys.argv[1]
assert (os.uname().nodename,stage) in [('mira-4090-9','forward'),('mira-4090-4','score')]
keys=json.load(open(r/'DATA_MANIFEST.json'))['fold']['val']
assert len(keys)==11 and all('_val' in k for k in keys)
keys=sorted(keys,key=lambda k:next((i for i,z in enumerate(['podo','sperm','jurkat','stem']) if z in k),4))
jobs=['R11_FG1_10k','C9_FG1_10k','N0_10k','R01_FG1_10k','R10_FG1_10k']
pidlock=(w/'locks'/stage).open('a')
fcntl.flock(pidlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def paired(job):
 d=w/job
 if not (d/'DONE.json').is_file():return False
 assert json.load(open(d/'DONE.json'))['actual']==10000
 for i in [200,2000,6000,10000]:
  ref=r/'C0_FG1_10k' if job.startswith('R01') else w/'R11_FG1_10k'
  if not (ref/f'pair{i}.json').exists():return False
  assert json.load(open(d/f'pair{i}.json'))==json.load(open(ref/f'pair{i}.json'))
 return True
def ready():
 return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>200*1024**2 and shutil.disk_usage(w).free>3*10**12
def export():
 tmp=w/'internal.csv.tmp'
 with tmp.open('w') as fp:
  out=csv.writer(fp)
  out.writerow(['model','case','D_cand_median','seed_raw','after','view','TP','FP','FN','bgFP','overlapFP','PQ','mSA','SQ','RQ','Dice','split','merge'])
  for k in keys:
   for j in jobs+['C0_FG1_10k']:
    d=(o if j=='C0_FG1_10k' else w/'val')/(j+'_'+k)
    if not (d/'BCD.json').is_file():continue
    q=json.load(open(d/'pipeline.json'))['Dcand']
    for row in json.load(open(d/'BCD.json')):
     assert row['case']==k and row['model']==j
     out.writerow([j,k,q[2] if q else 'NA',*[row[x] for x in ['raw','after','volume','TP','FP','FN','bgFP']],row['FP']-row['bgFP'],*[row[x] for x in ['PQ','mSA','SQ','RQ','Dice','split','merge']]])
 tmp.replace(w/'internal.csv')

def run(j,k):
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
 lock=None
 if stage=='forward':
  uid='GPU-af3a8aaa-805e-1ea5-b0c3-3e7df1719036'
  lock=(r.parent/(uid+'.lck')).open()
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return False
  def nv(q):
   return subprocess.check_output(['nvidia-smi','-i','3',q,'--format=csv,noheader,nounits'],text=True).strip()
  assert nv('--query-gpu=uuid')==uid
  if nv('--query-compute-apps=pid') or int(nv('--query-gpu=memory.used'))>=500:return False
  env.update(CUDA_VISIBLE_DEVICES=uid,GPU_INDEX='3')
 script='validate.py' if stage=='forward' else 'score78.py'
 if not ready():return False
 with (w/'logs'/(stage+'_'+j+'_'+k+'.log')).open('x') as stream:
  print(time.ctime(),stage,j,k,flush=True)
  c=subprocess.run([sys.executable,'-Bu',str(w/script),j,k],env=env,stdout=stream,stderr=subprocess.STDOUT)
 if c.returncode:print('ERROR',j,k,c.returncode,flush=True)
 if stage=='score':export()
 return True
if stage=='score':export()
print('watching internal only',keys,flush=True)
while True:
 missing=0
 for k in keys:
  for j in jobs:
   d=w/'val'/(j+'_'+k)
   if (d/('READY' if stage=='forward' else 'SCORED')).exists():continue
   missing+=1
   if (w/'logs'/(stage+'_'+j+'_'+k+'.log')).exists():continue
   if stage=='forward' and not paired(j):continue
   if stage=='score' and not (d/'READY').exists():continue
   if run(j,k):break
  else:continue
  break
 else:
  if not missing:break
  threading.Event().wait(90)
print('COMPLETE')
