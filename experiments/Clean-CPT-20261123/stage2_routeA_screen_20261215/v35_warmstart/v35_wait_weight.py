import ctypes,os,sys
from pathlib import Path
root=Path(__file__).resolve().parent
libc=ctypes.CDLL(None)
fd=libc.inotify_init()
assert fd>=0 and libc.inotify_add_watch(fd,os.fsencode(root),256|128)>=0
while not (root/'WEIGHT_READY.json').exists():os.read(fd,65536)
os.execv(sys.executable,[sys.executable,'-Bu',str(root/'v35_warm.py'),'W1'])
