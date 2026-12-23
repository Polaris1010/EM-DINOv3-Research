from pathlib import Path
import os,sys,select,subprocess
A=Path(__file__).parent
m,i,pid=sys.argv[1:]
run=m+'_FG1_10k'
d=A/run
if not (d/'DONE.json').exists():
 assert run.encode() in Path('/proc/'+pid+'/cmdline').read_bytes()
 import psutil
 print('waiting for',pid,run,flush=True)
 psutil.Process(int(pid)).wait()
assert (d/'DONE.json').exists()
for step in [10000,2000]:
 for n in [0,1]:
  subprocess.run(['bash','run27.sh',i,str(A/'internal.py'),m,str(n),str(step)],check=True)
  dest=A/(m+'_'+str(step))/['jiang25_vol2','muller21_high_c1'][n]
  subprocess.run([sys.executable,'-Bu',str(A/'swap.py'),str(n),str(dest)],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(Path.cwd()/'rescue20/bcd10k')),check=True)
