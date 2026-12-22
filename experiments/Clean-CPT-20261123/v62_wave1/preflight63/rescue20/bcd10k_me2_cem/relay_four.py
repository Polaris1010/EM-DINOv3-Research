from decode4 import R,B,models,val,grid,py,read,dump
from verify_four import verify,names
from lock4 import lock
import subprocess as sp,os,sys,time,threading,statistics as st,csv,concurrent.futures as cf
assert tuple(names)==models and len(grid)==36 and os.uname().nodename=='mira-4090-5'
os.environ['PYTHONPATH']=str(B/'decoder_cavity_inst_20261123')
def wait():threading.Event().wait(45)
def mem():return int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable:')).split()[1])/2**20
def idle(g):
    def query(t):return sp.check_output(['nvidia-smi','-i',str(g),'--query-'+t,'--format=csv,noheader,nounits'],text=True).strip()
    return int(query('gpu=memory.used'))<500 and not query('compute-apps=pid')
def predict(n,k,g):
    inside=k in val
    d=R/('internal' if inside else 'external')/n/k
    d.mkdir(parents=True,exist_ok=True)
    ready=d/('READY' if inside else 'done.json')
    if ready.exists():return
    if not inside:assert read(R/'bcd_internal_lock.json')['volumes']==list(val)
    need=435 if k==py else 220 if k=='salivary_gland' else 190
    while True:
        choices=range(4) if g is None else [g]
        gpu=next((i for i in choices if idle(i)),None)
        if gpu is not None and mem()>=need:break
        wait()
    print(time.ctime(),n,k,gpu,mem(),flush=True)
    with (d/'predict.log').open('a') as f:
        sp.run(['bash','run27.sh',str(gpu),str(R/'predict4.py'),n,k],stdout=f,stderr=f,check=True)
    assert ready.exists()
def internal(i):
    n=models[i]
    for k in val:
        predict(n,k,i)
        with (R/'internal'/n/k/'search.log').open('a') as h:
            sp.run([sys.executable,'-Bu',str(R/'decode4.py'),n,k],stdout=h,stderr=h,check=True)
def report(setting):
    old=R.parent/'bcd10k'
    orig=['N0_BCD_10k','P0_FG1_BCD_10k','FG1_BCD_10k','N2_FG0_BCD_10k']
    rows=[]
    lines=['# ME2 + CEM BCD 10k','Single seed 20261015. Non-blind external evaluation. No external tuning. Raw input protocol without pre-watershed black border correction for both arms.','ME2 only 10,000 updates vs 7,500 ME2 + 2,500 center-only CEM updates. Batch 2. No equal voxel exposure claim.','Internal 36-point mean PQ3D lock for all joint arms '+str(setting['thresholds'])+' vs archived ME2 lock '+str(read(old/'bcd_internal_lock.json')['thresholds'])+'. The calibration cohorts differ.','Minimum volume 15,000,000 nm³. MB1 excludes TEM-100. Historical spacing limitations apply.','|Training|Model|Scope|Dice3D|PQ3D|SQ|RQ|AP50|AP75|MAE|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for i in range(4):
        for root,n,arm in [(old,orig[i],'ME2'),(R,models[i],'ME2+CEM')]:
            a={}
            for k in keys:
                row=read(root/'external'/n/k/'done.json')
                assert row['model']==n and row['volume']==k and row['steps']==10000
                assert row['thresholds']==read(root/'bcd_internal_lock.json')['thresholds']
                a[k]=row;rows.append(dict(training=arm,**row))
            for scope,v in [('MB1_6',mb),('ME2_10',me),('ME2_11',list(me)+[py]),('Pyra',[py]),('ME2_8',None)]:
                def avg(m):
                    if v:return st.mean(a[k][m] for k in v)
                    return st.mean([a[py][m]]+[st.mean(a[k][m] for k in me if me[k]==c) for c in sorted(set(me.values()))])
                lines.append('|'+arm+'|'+n+'|'+scope+'|'+'|'.join('%.5f'%avg(m) for m in ['Dice3D','PQ3D','SQ','RQ','AP50','AP75','MAE'])+'|')
    assert len(rows)==136
    with (R/'per_volume.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
    (R/'per_volume.tmp').replace(R/'me2cem_per_volume.csv')
    (R/'summary.tmp').write_text('\n\n'.join(lines[:4])+'\n\n'+'\n'.join(lines[4:])+'\n')
    (R/'summary.tmp').replace(R/'ME2CEM_SUMMARY.md')
    (R/'ALL_DONE').touch(exist_ok=False)
if __name__=='__main__':
    print('READY',os.getpid(),time.ctime(),flush=True)
    assert len(models)==4 and models[3]=='N2_FG0_BCD_ME2CEM_10k'
    print('four arms',models,flush=True)
    while not (R/'FOUR_ACTIVE').exists():wait()
    for checkpoint in (50,200,2000,6000):
        while not verify(checkpoint):wait()
    while not all((R/n/'DONE.json').exists() for n in models):wait()
    assert verify(10000)
    runs=[read(R/n/'DONE.json') for n in models]
    assert len({x['cnn'] for x in runs})==1 and runs[1]['finit']==runs[2]['finit']
    assert all(x['valid']==runs[0]['valid'] for x in runs)
    assert all((R/n/f'iteration_{i}.pth').exists() for n in models for i in (2000,6000,10000))
    with cf.ThreadPoolExecutor(4) as pool:list(pool.map(internal,range(4)))
    setting=lock()
    print('LOCK',setting['thresholds'],flush=True)
    me={x['id']:x['me2'] for x in read(B.parent/'MitoVerse_data/splits/mitoem2.0.json')['volumes'] if x['split']=='test'}
    mb='c_elegans fly_brain glycolytic_muscle hela_cell lucchi_pp salivary_gland'.split()
    keys=mb+sorted(me)+[py]
    assert len(keys)==17 and len(set(me.values()))==7
    def ordinary(i):
        for k in keys:
            if k not in ('salivary_gland',py):predict(models[i],k,i)
    with cf.ThreadPoolExecutor(4) as pool:list(pool.map(ordinary,range(4)))
    for k in ('salivary_gland',py):
        for n in models:predict(n,k,None)
    while not all((R.parent/'bcd10k'/'external'/n/k/'done.json').exists() for n in ('N0_BCD_10k','P0_FG1_BCD_10k','FG1_BCD_10k') for k in keys):wait()
    assert len(setting['detail'])==8 and len(setting['grid_scores'])==36
    report(setting)
