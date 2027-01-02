import os,sys,time,subprocess as sp,json,socket,shutil,resource,hashlib
from pathlib import Path
X=Path(__file__).resolve().parents[1];B=X.parent
host=socket.gethostname();node='9'+host[-1];assert host=='mira-4090-'+host[-1] and node in '91 92 94 95 97 98 99'.split()
def call(s):
 return sp.run(s,shell=True,capture_output=True,text=True,timeout=12).stdout.strip()
def save(p,d):
 p=Path(p);t=p.with_suffix('.'+str(os.getpid())+'.tmp');t.write_text(json.dumps(d,default=str));t.replace(p)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def budget():
 m=Path('/proc/meminfo').read_text();a=int(m.split('MemAvailable:')[1].split()[0])/1048576
 cpu=len(os.sched_getaffinity(0));r={};lim=[a]
 for line in Path('/proc/self/cgroup').read_text().splitlines():
  _,name,s=line.split(':')
  if name and name not in ('memory','cpu,cpuacct','cpu'):continue
  root=Path('/sys/fs/cgroup')/name;p=root/s.lstrip('/')
  while p.is_relative_to(root):
   def rd(k):
    f=p/k
    return f.read_text().strip() if f.is_file() else ''
   l=rd('memory.max') or rd('memory.limit_in_bytes')
   c=rd('memory.current') or rd('memory.usage_in_bytes')
   if c:
    r[str(p)]=[l,c,rd('memory.events') or rd('memory.failcnt'),rd('memory.peak') or rd('memory.max_usage_in_bytes')]
    if l.isdigit() and int(l)<2**60:lim.append((int(l)-int(c))/2**30)
   q=rd('cpu.max') or (rd('cpu.cfs_quota_us')+' '+rd('cpu.cfs_period_us'))
   if q.strip() and q.split()[0].isdigit():cpu=min(cpu,int(q.split()[0])/int(q.split()[1]))
   if p==root:break
   p=p.parent
 A=min(lim)
 return dict(node=node,host=host,time=time.time(),available=a,A=A,safe=(A-max(32,A*.25))/1.3,cpu=cpu,groups=r,free=shutil.disk_usage(X).free/2**30,local=shutil.disk_usage('/opt').free/2**30)
def cards():
 apps=call('nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits')
 out=[]
 for l in call('nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total,memory.free,utilization.gpu --format=csv,noheader,nounits').splitlines():
  i,u,name,d,total,free,util=l.split(', ')
  p=[j.split(', ')[1] for j in apps.splitlines() if j.startswith(u)]
  out.append(dict(node=node,i=i,uuid=u,name=name,driver=d,total=int(total),free=int(free),util=int(util),pid=p,user=[call('ps -o user= -p '+j) for j in p]))
 return out
if __name__=='__main__':
 a=budget();a.update(gpu=cards(),io=call('cat /proc/pressure/io;cat /proc/loadavg'),env=call("which squeue; python -V; df -Th /opt .; findmnt -no OPTIONS -T ."),reserve=call("if command -v squeue;then squeue -w $(hostname);fi; tmux ls -F '#S' 2>/dev/null|grep -Ei 'queue|wait|r15|relay|gpu';ls /tmp /var/lock|grep -Ei 'gpu|reserve|queue|r15'|head -40"))
 try:(X/'locks/atomic_probe').mkdir();a['atomic']=1
 except FileExistsError:a['atomic']=0
 save(X/'resources'/f'{node}_{sys.argv[1]}.json',a)
 print(node,round(a['safe']),a['atomic'],round(a['local']),a['cpu'],[(i['i'],i['free'],i['pid'],i['driver']) for i in a['gpu']],a['reserve'])
