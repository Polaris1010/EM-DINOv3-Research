from data78 import *
import subprocess,threading,shutil,fcntl
exec((Y/'pyra78.py').read_text().split('def attempt(')[0])
j,prev={'mira-4090-7':('P0_FG1_10k','R11_FG1_10k'),'mira-4090-9':('C9_FG1_10k','N0_10k')}[host]
k=ts.pyra
d=path(j,k)
def wait():threading.Event().wait(45)
def go():
 if not free(1) or available()<205 or shutil.disk_usage(Y).free<3e12:return False
 uid=gpu(1,'--query-gpu=uuid')
 assert uid.startswith('GPU-'+prefix[1]+'-')
 try:lk=grab(Path(os.environ['r']).parent/(uid+'.lck'))
 except BlockingIOError:return False
 if not free(1) or available()<205:return False
 if d.exists():raise RuntimeError('prior output')
 (Y/'locks'/('pyra_'+j)).mkdir()
 print(time.ctime(),j,uid,available())
 cmd=['nice','-n','17',sys.executable,'-Bu',Y/'forward27.py',j,k]
 subprocess.run(cmd,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,OMP_NUM_THREADS='2'))
 return True
while not go():wait()
assert (d/'READY').exists()
print('WAIT_SCORE',time.ctime())
while True:
 if available()<438 or not (path(prev,k)/'SCORED').exists():wait();continue
 try:locks=[grab(z/'locks'/(host+'.cpu.'+str(i))) for i in (0,1)]
 except BlockingIOError:wait();continue
 if available()>=438:break
 del locks
print('SCORE',time.ctime(),available())
subprocess.run(['nice','-n','12',sys.executable,'-Bu',Y/'score78.py',j,k],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2'))
print('DONE',time.ctime())
