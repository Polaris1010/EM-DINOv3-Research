from pathlib import Path
import time,sys,subprocess,threading
U=Path(__file__).resolve().parent
seen=None
while True:
 a=(len(list((U/'jobs').glob('*.json'))),len(list((U/'pairs').glob('*.json'))))
 if a!=seen:
  print(time.ctime(),a)
  rc=subprocess.call([sys.executable,'-B',str(U/'finish27.py')])
  if rc:raise RuntimeError(rc)
  seen=a
  if a==(166,28):
   (U/'DONE').touch(exist_ok=False)
   break
 threading.Event().wait(45)
