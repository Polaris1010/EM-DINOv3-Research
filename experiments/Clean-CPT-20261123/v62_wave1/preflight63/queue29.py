from tables29 import *
import subprocess,select,ctypes,socket,traceback,shutil
pid,g,task=sys.argv[1:]
host=socket.gethostname()
def wait_end(pid):
    fd=ctypes.CDLL(None,use_errno=True).syscall(434,int(pid),0)
    if fd>=0:
        print('waiting for local process exit',pid,flush=True)
        select.select([fd],[],[])
        os.close(fd)
def run(log,*args):
    print('exec',g,args,flush=True)
    with log.open('a') as out:
        return subprocess.call(['bash','run27.sh',g,*args],stdout=out,stderr=out)
def refresh():
    try:update()
    except Exception:traceback.print_exc()
def external(m,k):
    d=a/'volumes'/(m+'_'+k)
    d.mkdir(parents=True,exist_ok=True)
    if (d/'done.json').exists():return
    with (a/(host+'.mem')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX if k==py or k=='salivary_gland' else fcntl.LOCK_SH)
        src=r/'extra23'/'volumes'/(m+'_'+k)
        if (lock['nm3'],lock['fg'],lock['seed'])==(0,.6,.95) and (src/'done.json').exists():
            for n in ('planes.csv','done.json'):shutil.copyfile(src/n,d/n)
        else:
            code=run(d/'score.log','ext29.py',m,k)
            if code:failed.append((m,k,code));print('failed',failed[-1],flush=True);return
    refresh()
def internal(m,s):
    for k in vs:
        dest=a/'internal'/f'{m}_{s}_{k}'
        if (dest/'COMPLETE').exists():continue
        code=run(a/f'{m}_{s}_{k}.log','mws29.py' if m==new[3] else 'int29.py',m,k,str(s))
        if code:failed.append((m,s,k,code));print('failed',failed[-1],flush=True)
        else:refresh()
print('START',host,os.getpid(),g,task,flush=True)
failed=[]
if task=='prior':
    assert host=='mira-4090-9' and g in ('0','1')
    if not (cal/'lock.json').exists():wait_end(pid)
else:
    assert task in new
    if not (r/task/'DONE.json').exists():wait_end(pid)
    assert read(r/task/'DONE.json')['actual']==10000
lock=read(cal/'lock.json')
assert min(lock['internal_pq'])>=0
print('FROZEN',lock,flush=True)
refresh()
keys=sorted(mb|set(me))+[py]
assert len(keys)==17
if task=='prior':
    for i,(m,k) in enumerate((m,k) for m in legacy for k in keys):
        if i%2==int(g):external(m,k)
else:
    for s in [2000,6000,10000]:internal(task,s)
    if task==new[4]:internal('FG1_CleanC0_100k_2k',2000)
    for k in keys:external(task,k)
update()
(a/f'{task}_{g}_exit.json').write_text(json.dumps(dict(failed=failed)))
assert not failed,failed
print('COMPLETE',task)
