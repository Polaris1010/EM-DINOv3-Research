from pathlib import Path
import subprocess as sp,os,time,sys,threading,resource,json,hashlib,fcntl
R=Path(__file__).resolve().parent
O=R/'border_prews'
host=os.uname().nodename
assert host in ('mira-4090-4','mira-4090-5')
cpu=host.endswith('-5')
guard=open(O/('move22_'+host+'.guard'),'a')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
def mem():return int(next(x for x in open('/proc/meminfo') if x.startswith('MemAvailable')).split()[1])/2**20
def idle():
    def query(q):return sp.check_output(['nvidia-smi','-i','0','--query-'+q,'--format=csv,noheader,nounits'],text=True).strip()
    if int(query('gpu=memory.used'))<500 and not query('compute-apps=pid'):return query('gpu=uuid')
def active6():
    for p in R.glob('external/*6k/me2-pyra_test01/predict.log'):
        if not (p.parent/'done.json').exists():return True
    return False
def stamp(*a):print(time.ctime(),host,*a,flush=True)
stamp('START',os.getpid(),mem())
key='me2-pyra_test01'
names=['N2_FG0_BCD_10k','P0_FG1_BCD_10k'] if cpu else ['FG1_BCD_10k','N0_BCD_10k']
if cpu:
    assert (O/'baseline_backup96/paired.json').is_file()
    assert 'native probabilities saved' in (R/('pyra_'+names[0]+'.log')).read_text()
    assert all((R/'spill'/names[0]/(x+'.bin')).stat().st_size==33554432000 for x in ('full','edge','dist'))
    resource.setrlimit(resource.RLIMIT_AS,(340*2**30,340*2**30))
for n in names:
    d=O/'external'/n/key
    if (d/'done.json').exists():continue
    assert (d/'worker/owner22').read_text().strip()=='move22'
    while True:
        gpu='' if cpu else idle()
        if gpu is not None and mem()>=(125 if n.startswith('P0') else 425) and not (cpu and not n.startswith('P0') and active6()):break
        stamp('defer',n,mem())
        threading.Event().wait(60)
    stamp('launch',n,gpu or 'CPU cache',mem())
    with (d/'move22.log').open('a') as log:
        p=sp.Popen([sys.executable,'-Bu',str(R/'border_pair.py'),n,key],env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=sp.STDOUT)
        stamp('PID',p.pid)
        rc=p.wait()
    assert rc==0,(rc,n)
    row=json.loads((d/'done.json').read_text())
    assert row['model']==n and row['volume']==key
    stamp('done',n,row['Dice3D'],row['PQ3D'])
    (d/'worker').rename(d/'move22_completed')
stamp('local complete')
if not cpu:
    code=(R/'border_pool.py').read_text().split('def work():')[0]
    sys.argv=[sys.argv[0],'2']
    ns={'__name__':'archive'}
    exec(code,ns)
    while not ns['summary']():threading.Event().wait(120)
    stamp('68/68 complete')
