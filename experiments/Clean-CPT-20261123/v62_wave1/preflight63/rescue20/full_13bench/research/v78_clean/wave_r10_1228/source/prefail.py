from base8 import *
import difflib
s=Y/'source'
for m in jobs:
 assert not path(m).exists() and not (Y/'locks'/('train_'+m)).exists()
 assert 'PosixPath' in (Y/'logs'/(m+'_train10.py.log')).read_text()
old=read(Y/'status/release')
files={}
delta=[]
for n in ['guard10.py','dispatch10.py','score10.py']:
 t=(s/n).read_text()
 assert sha(s/n)==old[n]
 (s/'original'/('first_'+n)).open('x').write(t)
 a=t.replace("Y/'audit/map'+host()+'.json'","Y/'audit'/('map'+host()+'.json')")
 if n!='guard10.py':
  a=a.replace("'slot_'","'dispatch2_'").replace("'.fail'","'.failed2'").replace("'cpu_'","'processor_'").replace("'.session'","'.attempt2'").replace("'.log'","'.attempt2.log'").replace("'.pid'","'.p2'").replace("'/release'","'/release2'").replace("'status/release'","'status/release2'").replace("'r10_'","'r10b_'").replace("+m+'.session", "+m+'.attempt2.log")
  a=a.replace("m+'.attempt2'","m+'.pane2'")
 compile(a,n,'exec')
 delta.extend(difflib.unified_diff(t.splitlines(True),a.splitlines(True),fromfile=n,tofile=n+'-fixed'))
 (s/n).write_text(a)
(s/'queue_fix.patch').write_text(''.join(delta))
dump(Y/'status/release2',{k:sha(s/k) for k in old})
print('No GPU claimed, no training started, queue stage preflight corrected')

