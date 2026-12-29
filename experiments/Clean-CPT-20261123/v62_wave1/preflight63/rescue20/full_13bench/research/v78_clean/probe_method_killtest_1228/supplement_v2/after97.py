from pathlib import Path
import os,sys,select,subprocess,time
assert Path.cwd().name=='supplement_v2'
pid=3204305
try:
 fd=os.pidfd_open(pid)
except ProcessLookupError:pass
else:
 assert 'single97.py' in Path('/proc/3204305/cmdline').read_bytes().decode()
 p=select.poll();p.register(fd,select.POLLIN);p.poll()
print('previous process ended',time.ctime())
assert not subprocess.check_output(['nvidia-smi','-i','3','--query-compute-apps=pid','--format=csv,noheader']).strip()
assert subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()=='GPU-5a68cc29-a13a-bf90-858e-079e14de807a'
os.execv(sys.executable,[sys.executable,'-Bu','pending97.py'])

