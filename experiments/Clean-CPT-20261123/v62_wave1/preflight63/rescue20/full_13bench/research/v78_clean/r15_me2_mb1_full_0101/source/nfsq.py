from dispatch import *
assert node=='95'
for m in [m for m in models if m.endswith('17')]:
 d=X/'pred'/('py_'+m)
 while not (d/'READY').exists() or budget()['safe']<265:time.sleep(45)
 if (X/'locks'/('dec_'+m)).exists():continue
 assert read(X/'locks'/('py_'+m)/'owner')['host']==host
 with (X/'logs'/('localdec_'+m)).open('ab') as f:
  if sp.run([sys.executable,'-Bu','source/nfsdecode.py',m],stdout=f,stderr=f).returncode:break
