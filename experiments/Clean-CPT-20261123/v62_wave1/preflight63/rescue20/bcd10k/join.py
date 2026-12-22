import os,sys,select,ctypes,subprocess
from pathlib import Path
r=Path(__file__).resolve().parent
def join(pid):
    fd=ctypes.CDLL(None,use_errno=True).syscall(434,int(pid),0)
    if fd>=0:
        select.select([fd],[],[])
        os.close(fd)
if __name__=='__main__':
    join(sys.argv[1])
    assert (r/'LABELS_READY').exists()
    subprocess.run(['bash',str(r/'launch.sh')],check=True)
