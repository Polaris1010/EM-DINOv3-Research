from dispatch import *
assert node=='98'
while True:
 if any((X/'locks'/('M2_test_'+n)/'FAILED').exists() for n in ['lucchi_pp','me2-stem_test01']):break
 if all((X/'locks'/('M2_test_'+n)/'DONE').exists() for n in ['lucchi_pp','me2-stem_test01']):break
 time.sleep(60)
for m in [m for m in models if m.endswith('15')]:
 d=X/'pred'/('py_'+m)
 while not (d/'READY').exists() or budget()['safe']<265:time.sleep(45)
 if (X/'locks'/('dec_'+m)).exists():continue
 assert read(X/'locks'/('py_'+m)/'owner')['host']==host
 with (X/'logs'/('localdec_'+m)).open('ab') as f:
  if sp.run([sys.executable,'-Bu','source/localdecode.py',m],stdout=f,stderr=f).returncode:break
