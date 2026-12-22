from pathlib import Path
import fcntl,time,os,json,sys,subprocess,shutil
g=sys.argv[1]
host=os.uname().nodename
assert host in ('mira-4090-8','mira-4090-5') and g in ('0','1','2','3')
r=Path('rescue20');a=r/'extra23';old=r/'external22'
models=['N0','N2','FG1_C00_30k','FG1_C01-aug_30k','FG1_CleanC0_100k_2k','FG1_CleanC0_100k_10k','FG1_CleanC0_100k_10k_at2k','FG1_sqrtN_30k']
vols=[x['volume_id'] for x in json.loads(Path('../../routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text()) if x['split']=='test' and x['dataset'] in ('MB1','ME2') and x['volume_id']!='ME2-Pyra']
assert len(vols)==16
py='me2-pyra_test01'
todo=[(m,k) for k in ['glycolytic_muscle','muller21_high_c4','muller21_low_c3','salivary_gland'] for m in ['N0']]+[('FG1_C01-aug_30k','fly_brain'),(models[-2],'fly_brain')]+[(m,py) for m in models]+[(m,k) for m in models for k in vols]
def query(q):return subprocess.check_output(['nvidia-smi','-i',g,q,'--format=csv,noheader,nounits'],text=True).strip()
def safe():
    if int(query('--query-gpu=memory.free'))<14800:return False
    for p in query('--query-compute-apps=pid').splitlines():
        try:cmd=Path('/proc',p,'cmdline').read_bytes().split(b'\0')
        except OSError:return False
        if not any(s in cmd for s in [b'py23.py',b'post23b.py',b'replay21.py']):return False
    return True
def take(lock):
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);return True
    except BlockingIOError:return False
while True:
    pending=False;started=False
    for m,k in dict.fromkeys(todo):
        d=a/'volumes'/(m+'_'+k)
        if (d/'done.json').exists() or (d/'failed').exists():continue
        pending=True
        if m.startswith('FG1') and not ((r/m/'DONE.json').is_file() or (m==models[-2] and (r/models[-3]/'iteration_2000.pth').is_file())):continue
        if not safe():break
        if int(next(x for x in open('/proc/meminfo') if x.startswith('MemAvailable')).split()[1])<(320 if k==py else 135)*1024**2:continue
        prev=old/d.name;prev.mkdir(exist_ok=True);d.mkdir(parents=True,exist_ok=True)
        with (prev/'lock').open('a') as f,(old/'big.lock').open('a') as big:
            if not take(f) or (d/'done.json').exists():continue
            if k in (py,'salivary_gland') and not take(big):continue
            started=True
            print(time.ctime(),'START',m,k,flush=True)
            with (d/'run.log').open('a') as log:
                ret=subprocess.call(['bash','rescue_start.sh',g,'external23.py',m,k],stdout=log,stderr=log)
            print(time.ctime(),'EXIT',m,k,ret,flush=True)
            if ret:
                with (d/'tries').open('a') as log:log.write(str(ret)+'\n')
                if len((d/'tries').read_text().splitlines())>=2:(d/'failed').touch()
            elif m in [models[i] for i in [0,1,2,4,5]] and k!=py and not (prev/'done.json').exists():
                shutil.copyfile(d/'planes.csv',prev/'planes23.csv')
                os.link(d/'done.json',prev/'done.json')
            break
    if not pending:break
    if not started:time.sleep(60)
