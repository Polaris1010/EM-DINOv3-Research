from decode import R,B,models,read,py
import sys,os,time,subprocess,threading,statistics,csv
from pathlib import Path
O=R/'border_prews'
me={x['id']:x['me2'] for x in read(B.parent/'MitoVerse_data/splits/mitoem2.0.json')['volumes'] if x['split']=='test'}
mb='c_elegans fly_brain glycolytic_muscle hela_cell lucchi_pp salivary_gland'.split()
keys=sorted(me,key=lambda k:(not k.startswith('muller'),k))+mb+[py]
assert len(keys)==17 and len(set(me.values()))==7 and read(O/'admitted.json')['passed']
g=sys.argv[1]
host=os.uname().nodename
assert host in ('mira-4090-4','mira-4090-6')
six=host.endswith('-6')
assert g in ('123' if six else '23')
def smi(q):return subprocess.check_output(['nvidia-smi','-i',g,'--query-'+q,'--format=csv,noheader,nounits'],text=True).strip()
def mem():return int(next(x for x in open('/proc/meminfo') if x.startswith('MemAvailable:')).split()[1])/2**20
def summary():
    rows=[]
    for n in models:
        for k in keys:
            f=O/'external'/n/k/'done.json'
            if f.exists():
                x=read(f)
                assert x['volume']==k and x['model']==n and x['thresholds']==read(R/'bcd_internal_lock.json')['thresholds']
                y=read(R/'external'/n/k/'done.json')
                rows.append(dict(x,**{'raw_'+a:y[a] for a in ('FP','FN','SQ','RQ','AP50','AP75','Merge','Split')}))
    def write(name,data):
        tmp=O/(name+host+g+'.tmp')
        with tmp.open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(a for x in data for a in x)))
            w.writeheader();w.writerows(data)
        tmp.replace(O/name)
    if rows:write('paired_volumes.csv',rows)
    if len(rows)!=68:return False
    agg=[]
    for n in models:
        a={x['volume']:x for x in rows if x['model']==n}
        for scope,v in [('MB1_6',mb),('ME2_10',me),('ME2_11',list(me)+[py]),('Pyra',[py]),('ME2_8',None)]:
            def avg(m):
                if v:return statistics.mean(a[k][m] for k in v)
                return statistics.mean([a[py][m]]+[statistics.mean(a[k][m] for k in me if me[k]==c) for c in set(me.values())])
            agg.append(dict(model=n,scope=scope,**{m:avg(m) for m in ['original_dice','Dice3D','delta_dice','original_pq','PQ3D','delta_pq','SQ','RQ','AP50','AP75']}))
    write('paired_summary.csv',agg)
    (O/'PAIRED_68_DONE').touch()
    return True
def work():
    if six and g=='2' and summary():return True
    if (O/'PAIRED_68_DONE').exists():return True
    if int(smi('gpu=memory.used'))>=500 or smi('compute-apps=pid'):return
    for k in keys[:3]+['salivary_gland']+keys[3:-2]+[py]:
        for n in models[::-1]:
            d=O/'external'/n/k
            if (d/'done.json').exists():continue
            if n==models[-1] and ((k==keys[0] and Path('/proc/1002597').exists()) or k in ('muller21_high_c2','salivary_gland') and not (six and g==('1' if k.startswith('muller') else '3'))):continue
            if k=='salivary_gland':
                if not six or g!='3' or mem()<390:continue
            elif not (R/'external'/n/k/'done.json').exists():continue
            if k==py:
                if not six or g!='3' or mem()<425 or not (O/'baseline_backup96'/'paired.json').exists():continue
                if any(not (O/'external'/m/j/'done.json').exists() for m in models for j in keys[:-1]):continue
            if mem()<(365 if six else 335):continue
            d.mkdir(exist_ok=True,parents=True)
            claim=d/'worker'
            try:claim.mkdir()
            except FileExistsError:continue
            try:
                if (d/'done.json').exists():continue
                if len(list(d.glob('failed_*')))>=2:continue
                print(time.ctime(),host,g,n,k,'RAM',mem(),flush=True)
                with (d/'pair.log').open('a') as f:
                    rc=subprocess.call([sys.executable,'-Bu',str(R/'border_pair.py'),n,k],stdout=f,stderr=f,env=dict(os.environ,CUDA_VISIBLE_DEVICES=smi('gpu=uuid')))
                if rc or not (d/'done.json').exists():
                    (d/('failed_'+str(time.time_ns()))).touch()
                    print('ERROR',n,k,rc,flush=True)
                return 'ran'
            finally:claim.rmdir()
print('READY',host,g,os.getpid(),mem(),flush=True)
while True:
    status=work()
    if status is True:break
    if status!='ran':threading.Event().wait(60)
