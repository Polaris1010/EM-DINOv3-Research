import sys,subprocess,time,os
from pathlib import Path
root=Path('night98')
def idle():
 def query(q):return subprocess.check_output(['nvidia-smi','-i','0',q,'--format=csv,noheader,nounits'],text=True).strip()
 return int(query('--query-gpu=memory.used'))<400 and not query('--query-compute-apps=pid')
def go(tag,model,*args):
 path=root/tag
 if (path/'DONE').exists():return True
 if path.exists():return False
 while not idle():time.sleep(45)
 print(time.ctime(),tag)
 with (root/(tag+'.log')).open('x') as f:
    ret=subprocess.run([sys.executable,'-Bu','five_transfer.py',str(path),model,*args],stdout=f,stderr=f)
 if ret.returncode:raise RuntimeError(tag)
 return True
while not (root/'matched2k.csv').exists():time.sleep(45)
for model in ['P0','Clean-C0_100k','Clean-C1_100k']:
 go(model,model,'base')
for model in ['Clean-C0_100k','Clean-C1_100k']:go(model+'_shared','P0','transfer',model)
jobs={f'{a}_{n}':Path(f'w2_b/{a}/formal/checkpoints/step{n:09d}') for n in (10000,20000,30000) for a in ['C00','C10','C01-aug']}
while jobs:
 for tag,p in list(jobs.items()):
    if (p/'COMPLETE.json').exists() and go(tag,'P0',tag,str(p)):del jobs[tag]
 if jobs:time.sleep(90)
(root/'ALL_DONE').touch()
