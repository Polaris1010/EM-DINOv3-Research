from data78 import *
import threading
assert os.uname().nodename=='mira-4090-7' and sys.argv[1] in ('1','2')
print('Reserved for APG after internal and R11 forward jobs')
for _ in range(1440):
 if len(list((Path(os.environ['z'])/'val').glob('*/READY')))==44 and all((path(j,k)/'READY').is_file() for j in models[:-1] for k in keys):
  os.execv(sys.executable,[sys.executable,'-Bu',str(Y/'queue78.py'),'apg',sys.argv[1]])
 threading.Event().wait(90)
