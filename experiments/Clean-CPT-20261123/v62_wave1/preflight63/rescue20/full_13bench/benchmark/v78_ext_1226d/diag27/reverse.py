from pathlib import Path
import subprocess,os,sys,threading,time
d=Path(__file__).parent;sys.path.insert(0,str(d.parent))
from data78 import *
node=os.uname().nodename
def mem():return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1024**2
for k in reversed(keys[6:]):
 for m in ['R11_FG1_10k','P0_FG1_10k']:
  dest=d/(m+'_'+k+'.json')
  if dest.exists():continue
  while mem()<258 or (mem()>400 and mem()<455 and not (path('R11_FG1_10k' if node.endswith('7') else 'N0_10k',ts.pyra)/'SCORED').exists()):threading.Event().wait(45)
  try:(d/('ticket_'+m+k)).mkdir()
  except FileExistsError:continue
  print(time.ctime(),m,k,mem())
  rc=subprocess.call(['nice','-n','19',sys.executable,'-Bu',d/'attrib27.py',m,k])
  if rc:print('FAIL',rc,m,k);break

