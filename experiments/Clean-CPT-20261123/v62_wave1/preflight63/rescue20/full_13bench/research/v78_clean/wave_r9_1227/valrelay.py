from base8 import *
from plan import timewait
assert host()=='97' and reserve('valrelay')
while True:
 need=any((path(m)/f'step{n}.READY').exists() and not (Y/'validation'/f'{m}_{n}.json').exists() for n in (200,2000,6000,10000) for m in jobs)
 need|=any((path(m)/'DONE.json').is_file() and not (rel(m,k)/'ready').exists() for m in jobs for k in V)
 if need:
  if subprocess.check_output(['nvidia-smi','-i','3','--query-compute-apps=pid','--format=csv,noheader']).strip():
   timewait(60);continue
  task=subprocess.Popen([sys.executable,'-Bu',str(Y/'v9.py'),'3'])
  print('pid',task.pid,time.ctime(),flush=True)
  assert task.wait()==0
 if all((rel(m,k)/'ready').exists() for k in V for m in jobs):break
 timewait(45)
