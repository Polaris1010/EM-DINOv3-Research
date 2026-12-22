"""Only the legacy .99 queue. Let incumbent workers keep their existing jobs."""
from tables29 import *
import subprocess as sp, socket, signal, selectors, threading, traceback, ctypes, itertools
assert socket.gethostname()=='mira-4090-9'
w=a/'speed99'
guard=(w/'dispatch.lock').open('a')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
lock=read(cal/'lock.json')
assert read(w/'verified.json')['lock']==lock and (lock['fg'],lock['seed'],lock['nm3'])==(.6,.95,15000000)
keys=sorted(mb|set(me))+[py]
jobs=list(itertools.product(legacy,keys))
dest=lambda j:a/'volumes'/'_'.join(j)
done=lambda j:(dest(j)/'done.json').is_file()
def log(*args):print(time.strftime('%FT%TZ',time.gmtime()),*args,flush=True)
def mem():
    x={k:int(v.strip().split()[0])/1048576 for k,v in (line.split(':') for line in Path('/proc/meminfo').read_text().splitlines()) if k in ('MemAvailable','MemTotal')}
    return x['MemAvailable'],x['MemTotal']
def rss(pid):
    try:return int(next(x for x in Path(f'/proc/{pid}/status').read_text().splitlines() if x.startswith('VmRSS:')).split()[1])/1048576
    except (OSError,StopIteration):return 0.
def gpu(i):
    def query(q):return sp.check_output(['nvidia-smi','-i',str(i),q,'--format=csv,noheader,nounits'],text=True).strip()
    return not query('--query-compute-apps=pid') and int(query('--query-gpu=memory.used'))<500
def oom():return int(next(x for x in Path('/proc/vmstat').read_text().splitlines() if x.startswith('oom_kill ')).split()[1])
oom0=oom()
def pressure():
    return float(Path('/proc/pressure/memory').read_text().splitlines()[1].split()[1].split('=')[1])
# Keep at least 64 GiB for other users and the OS, including predicted growth.
# The previous Pyra session hit 260.7 GiB. Only one Pyra is admissible.
base={}
for k in keys:
    f=r/'external22'/('input_'+k)
    xn=(f/'x.npy').stat().st_size/2**30
    vn=math.prod(read(f/'props.json')['shape_before_cropping'])/2**30
    base[k]=max(16,math.ceil(8+max(7*xn,50*vn,5*xn+10*vn)))
base[py]=314
base['salivary_gland']=120
peaks={};running={};failed=set()
if (w/'peaks.json').exists():peaks.update(read(w/'peaks.json'))
def cost(k):return max(base[k],math.ceil(1.2*peaks.get(k,0)+3))
def update_peaks(k,n):
    peaks[k]=max(peaks.get(k,0),n)
    t=w/'peaks.tmp';t.write_text(json.dumps(peaks));t.replace(w/'peaks.json')
def status():
    available,total=mem()
    loads=[(job[1],rss(p.pid),res) for p,job,res in running.values()]
    if not managed:
        # Until the legacy lock is acquired, reserve a full Pyra and a second
        # medium-volume allocation even if that original worker is idle.
        loads.extend([(py,rss(4182928),cost(py)),('handover',0,40)])
    rem=min(total-64-sum(max(z,t) for _,z,t in loads),available-64-sum(max(0,t-z) for _,z,t in loads))
    if pressure()>.5 or oom()!=oom0:rem=-1
    return round(rem,2),round(available,2),loads
# Block on the same advisory lock as the legacy workers. It is only granted
# after all current in-flight work has closed its log and released the lock.
# Leave the next unscored item per legacy lane to that lane on release.
sel=selectors.DefaultSelector()
read_end,write_end=os.pipe()
sel.register(read_end,selectors.EVENT_READ,None)
handover=(a/'mira-4090-9.mem').open('a')
def acquire():
    fcntl.flock(handover,fcntl.LOCK_EX)
    os.write(write_end,b'1')
managed=False
incumbents={0:4139311,1:4139314}
def reserved():
    result=set()
    for lane in [0,1]:
        if not Path('/proc/'+str(incumbents[lane])).exists():continue
        remaining=[job for job in jobs[lane::2] if not done(job)]
        result.update(remaining[:1 if managed else 8])
    return result
def on_lock():
    global managed
    os.read(read_end,1);sel.unregister(read_end)
    managed=True
    log('exclusive handover complete, legacy jobs retained',sorted(reserved()))
def spawn(g,j):
    rem,avail,loads=status()
    if rem<cost(j[1]) or done(j):return False
    d=dest(j);d.mkdir(exist_ok=True)
    if (d/'score.log').exists() and (d/'score.log').stat().st_size:
        failed.add(j);log('refuse to overwrite existing log',j);return False
    with (d/'score.log').open('a') as stream:
        p=sp.Popen(['bash','run27.sh',str(g),'ext29.py',*j],stdout=stream,stderr=stream)
    running[g]=(p,j,cost(j[1]))
    fd=ctypes.CDLL(None).syscall(434,p.pid,0)
    assert fd>=0
    sel.register(fd,selectors.EVENT_READ,g)
    log('START',g,p.pid,j,'reserve',cost(j[1]),'available',avail,'headroom after reservations',round(rem-cost(j[1]),1))
    return True
def finish(fd,g):
    p,j,res=running.pop(g)
    _,sts,usage=os.wait4(p.pid,0)
    p.returncode=os.waitstatus_to_exitcode(sts)
    sel.unregister(fd);os.close(fd)
    pk=usage.ru_maxrss/1048576
    update_peaks(j[1],pk)
    log('EXIT',g,j,'code',p.returncode,'peak GiB',round(pk,2))
    if p.returncode or not done(j):failed.add(j)
    else:
        try:update()
        except Exception:traceback.print_exc()
def main():
    log('start',os.getpid(),'reserve',base,'memory',mem(),'lock',lock)
    threading.Thread(target=acquire,daemon=True).start()
    while True:
        outstanding=[j for j in jobs if not done(j)]
        hold=reserved()
        pending=[j for j in outstanding if j not in hold and j not in failed and not any(x[1]==j for x in running.values())]
        if not running and managed and not pending:break
        for g in ([0,1,2] if managed else [2]):
            if g in running or not pending or not gpu(g):continue
            rem,avail,loads=status()
            candidates=[j for j in pending if cost(j[1])<=rem and (j[1]!=py or all(k!=py for k,_,_ in loads))]
            # Before handover only the tail of the other models is safe to claim.
            if not managed:candidates=[j for j in candidates if legacy.index(j[0])>=5 and j[1]!=py and cost(j[1])<=65]
            if not candidates:continue
            j=min(candidates,key=lambda x:(x[1]!=py,-cost(x[1]),legacy.index(x[0]) if managed else -legacy.index(x[0])))
            if spawn(g,j):pending.remove(j)
        # pidfd events wake immediately. Timed resource refresh only on the node.
        for ev,_ in sel.select(45):
            if ev.data is None:on_lock()
            else:finish(ev.fd,ev.data)
        if oom()!=oom0 and not running:raise RuntimeError('new OOM event, hand back to original queue')
    log('release to original workers',sorted(reserved()),'errors',list(failed))
    (w/'dynamic_exit.json').write_text(json.dumps(dict(failed=list(failed),reserved=list(reserved()))))
try:main()
finally:
    if running:
        for p,_,_ in running.values():p.wait()
    handover.close()
