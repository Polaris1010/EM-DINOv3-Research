from data78 import *
import threading,subprocess,fcntl
lock=(Y/'report.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
old=-1
for _ in range(3600):
 count=sum((path(j,k)/'SCORED').exists() for j in models for k in keys+([ts.pyra] if j!='APG' else []))
 if count!=old:
  print(time.ctime(),count,flush=True)
  if not subprocess.call([sys.executable,'-B',Y/'report.py']):old=count
 if old==84:break
 threading.Event().wait(65)
