from dispatch import *
assert node=='98'
i=sys.argv[1];ss=str(int(i)+14)
while not sp.run(['tmux','has-session','-t','=r15r'+i],stderr=sp.DEVNULL).returncode:time.sleep(15)
for k in ['H','ZIB','PIB','IB']:
 m=k+'-'+ss
 if (X/'locks'/('tem2_'+m)).exists():continue
 while True:
  time.sleep(8)
  try:uid=free(i)
  except AssertionError:time.sleep(50);continue
  if (X/'locks'/uid).exists() or budget()['safe']<60:time.sleep(60);continue
  with (X/'logs'/('finish_'+m)).open('ab') as out:
   ret=sp.run([sys.executable,'-Bu','source/temretry.py',i,m],stdout=out,stderr=out)
  if (X/'locks'/('tem2_'+m)).exists():break
  if ret:time.sleep(90)
