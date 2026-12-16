"""Generate the paired report when all four completed screens are on disk."""
import ctypes,os
from pathlib import Path
from factorial_report import arms,volumes,run
root=Path(__file__).resolve().parent
lib=ctypes.CDLL(None)
fd=lib.inotify_init()
assert fd>=0
for arm in arms:
    assert lib.inotify_add_watch(fd,os.fsencode(root/arm),8|128)>=0
while True:
    if all((root/arm/f'screen{v}.json').exists() for arm in arms for v in volumes):
        run(root,root/'factorial_v34')
        print('FACTORIAL_READY',flush=True)
        break
    os.read(fd,65536)
