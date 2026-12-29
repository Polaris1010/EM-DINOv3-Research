from base8 import *
from plan import timewait
def alive(n):
 return subprocess.run(['tmux','has-session','-t','='+n],capture_output=True).returncode==0
p={}
while True:
 for i in range(4):
  n=jobs[i] if host()=='99' else jobs[4+i] if i!=3 else 'phase'
  if alive('r8'+n):continue
  if i in p and p[i].poll() is None:continue
  if i in p and p[i].returncode!=0:continue
  if not any((path(m)/f'step{s}.READY').is_file() and not (Y/'validation'/f'{m}_{s}.json').exists() and not (Y/'locks'/f'v_{m}_{s}_patch').exists() for m in jobs for s in (200,2000,6000,10000)) and not any((path(m)/'DONE.json').exists() and not (rel(m,k)/'ready').exists() and not (Y/'locks'/f'v_{m}_10000_{k}').exists() for m in jobs for k in V):continue
  p[i]=subprocess.Popen([sys.executable,'-Bu',str(Y/'v8.py'),str(i)],stdout=open(Y/'logs'/f'val{host()}_{i}.log','a'),stderr=subprocess.STDOUT)
  print(i,p[i].pid,time.ctime(),flush=True)
 if all((rel(m,k)/'ready').exists() for m in jobs for k in V) and all(v.poll()!=None for v in p.values()):break
 timewait(30)
