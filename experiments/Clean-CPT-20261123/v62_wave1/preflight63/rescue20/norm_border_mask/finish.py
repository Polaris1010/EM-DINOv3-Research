"""Event-driven report once both last GPU+CPU sessions exit, no polling."""
import os,sys,ctypes,select,subprocess
from pathlib import Path
from inputs import out
for pid in (3110917,3110921):
 fd=ctypes.CDLL(None).syscall(434,pid,0)
 if fd>=0:
  print('await owned worker',pid)
  select.select([fd],[],[]);os.close(fd)
assert len(list(out.glob('*/score.json')))==14
subprocess.run([sys.executable,'-Bu',out/'write_report.py'],check=True)
