"""Block on the two exact prerequisites. Check GPU owner and memory immediately before spawn."""
from pathlib import Path
import sys,os,select,subprocess,socket
from inputs import out
model,g,prior=sys.argv[1:]
assert socket.gethostname()=='mira-4090-4'
assert (model,g,prior) in [('N2cos29_10k','0','3106681'),('FG1_BF26_6k','3','3106691')]
key='muller21_high_c1'
def wait_for(pid,proof):
 if proof.is_file():return
 import ctypes
 fd=ctypes.CDLL(None,use_errno=True).syscall(434,int(pid),0)
 if fd<0:
  assert proof.is_file()
  return
 if fd is not None:
  print('waiting on pid',pid,flush=True)
  select.select([fd],[],[]);os.close(fd)
 assert proof.is_file(),proof
wait_for('3100188',out/f'{key}_pad_mask.json')
wait_for(prior,out/f'{model}_{key}_clean_mask'/'score.json')
def smi(q):return subprocess.check_output(['nvidia-smi','-i',g,'--query-'+q,'--format=csv,noheader,nounits'],text=True).strip()
if smi('compute-apps=pid') or int(smi('gpu=memory.used'))>=500:raise SystemExit('busy - not launched')
assert int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))>170*1048576
args=[model,key,'pad_mask']
print('launch',args,g,flush=True)
subprocess.run(['bash','run27.sh',g,out/'infer.py',*args,'on'],check=True)
subprocess.run(['nice','-n','12',sys.executable,'-Bu',out/'score.py',*args],check=True)
print('complete',flush=True)
