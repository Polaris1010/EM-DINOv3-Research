"""Resume missing scores on .95 with the original immutable internal lock."""
import os, sys, time, hashlib, concurrent.futures
from pathlib import Path
from relay import R, B, keys, models, py, job, idle, report, join, read, check

lock = R / 'bcd_internal_lock.json'
digest = hashlib.sha256(lock.read_bytes()).hexdigest()
settings = read(lock)
assert settings['models'] == list(models) and settings['volumes']==['jiang25_vol2','muller21_high_c1']
assert all(read(R/n/'DONE.json')['actual']==10000 for n in models)
assert os.uname().nodename=='mira-4090-5'
orig=os.environ.get('PYTHONPATH','')
def run(g,n,k):
    assert hashlib.sha256(lock.read_bytes()).hexdigest()==digest
    job(g,n,k)
    assert (R/'external'/n/k/'done.json').is_file()
def remaining(names):
    return [(n,k) for k in keys if k not in ('salivary_gland',py) for n in names if not (R/'external'/n/k/'done.json').is_file()]
def finish(names):
    tasks=remaining(names)
    def worker(g):
        for n,k in tasks[g::4]:run(g,n,k)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(worker,range(4)))
    for k in ('salivary_gland',py):
        for n in names:run(next((g for g in range(4) if idle(g)),0),n,k)
if __name__=='__main__':
    old=int(sys.argv[1])
    print('original lock',digest,'prior relay',old,flush=True)
    os.environ['PYTHONPATH']=os.pathsep.join(filter(None,(orig,str(B/'decoder_cavity_inst_20261123'))))
    for n,k in remaining(models[:1]):
        if not Path(f'/proc/{old}').exists():break
        run(0,n,k)
    join(old)
    if (R/'ALL_DONE').exists():sys.exit(0)
    check(10000,True)
    finish(models)
    report(models,settings)
    if all(idle(i) for i in range(4)):
        extra=tuple(n.replace('_10k','_6k') for n in models[2:])
        finish(extra)
        report(models+extra,settings)
    (R/'ALL_DONE').touch(exist_ok=False)
