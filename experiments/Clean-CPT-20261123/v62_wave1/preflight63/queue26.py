from pathlib import Path
import csv,statistics as st,json,os,sys,time,hashlib,math
r=Path('rescue20');a=r/'extra23'
F=Path('../../../../frontier_baselines_20261202').resolve()
py='me2-pyra_test01'
ck='dice iou PQ SQ RQ AP50 AP75 F1_50 F1_75 MAE'.split()
k3='Dice3D IoU3D PQ3D SQ RQ AP50 AP75 F1_50 F1_75 MAE TP FP FN Merge Split FP_lt1000'.split()
vs=['jiang25_vol2','muller21_high_c1']
D=['N0','N1','N2','N3','FG1_C00_30k','FG1_C01-aug_30k','FG1_CleanC0_100k_2k','FG1_CleanC0_100k_10k_at2k','FG1_CleanC0_100k_10k','FG1_sqrtN_30k']
def read(f):return json.loads(f.read_text())
def rows(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def save(p,rr):
 if not rr:return
 t=a/(p.name+'.tmp')
 with t.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rr for k in x)))
    w.writeheader();w.writerows(rr)
 t.replace(p)
def write(p,txt):
 t=a/(p.name+'.tmp');t.write_text(txt);t.replace(p)
def avg(rr,ks):
 return {k:st.mean(float(x[k]) for x in rr) if all(x.get(k) not in (None,'') for x in rr) else None for k in ks}
def fmt(v):return ('%.5f'%float(v)) if v not in ('',None) else 'NA'
def table(rr,ks):
 return '\n'.join(['|model|'+'|'.join(ks)+'|','|---|'+'---|'*len(ks)]+['|'+x['model']+'|'+'|'.join(fmt(x.get(k)) for k in ks)+'|' for x in rr])
info="""Non-blind retrospective evaluation. Single decoder seed per current configuration. Joint includes ME2 train supervision. μSAM2 training overlaps ME2 and Lucchi. External GT used for scoring only. CEM locks use 175 validation views, Joint adds 100 Jiang25 validation slices. MB1 7 includes TEM-100, MB1 6 excludes TEM-100. Han24 and Pyra scored on valid pixels only. Pyra XYZ 8×8×30 nm. Dice and IoU are semantic, AP is instance accuracy at the stated threshold. 2D scores average planes then volumes. ME2 8 averages volumes within each subset first. No incomplete scope enters the table. NA denotes unavailable metrics. Historical Wave and MitoNet Pyra SQ/RQ reconstructed per slice from PQ and F1@50 where possible. 3D small FP counts unmatched instances under 1000 voxels. Merge/Split counts multi-ID overlaps. Historical MB1 Z spacing provisional. FG1 2k standalone and 10k_at2k use distinct schedules."""
def report(path,title,rr,note=''):
 save(r/(path+'.csv'),rr)
 parts=['# '+title,info,note]
 for typ,scope in dict.fromkeys((x['mode'],x['scope']) for x in rr):
    q=[x for x in rr if x['mode']==typ and x['scope']==scope]
    parts.extend(['## '+typ+' '+scope,table(q,k3 if typ=='3D' else ['hole_ratio','square_holes'] if scope=='hq' else ck)])
 write(r/(path+'.md'),'\n\n'.join(parts)+'\n')
me={x['id']:x['me2'] for x in read(F.parents[1]/'MitoVerse_data/splits/mitoem2.0.json')['volumes'] if x['split']=='test'}
assert len(me)==10 and len(set(me.values()))==7
mb=set('c_elegans fly_brain glycolytic_muscle hela_cell lucchi_pp salivary_gland'.split())
def pools(model,typ,d):
 k=k3 if typ=='3D' else ck
 result=[]
 for scope,keys,n in [('MB1_7',mb|{'TEM-100'},2595),('MB1_6',mb,2495),('ME2_10',set(me),5102),('Pyra',{py},500),('ME2_11',set(me)|{py},5602)]:
    if not keys<=d.keys():continue
    q=[d[i] for i in sorted(keys)]
    assert sum(int(x['n']) for x in q)==n,(model,scope)
    result.append(dict(model=model,mode=typ,scope=scope,n=n,**avg(q,k)))
    if scope=='ME2_11':
        z=[avg([d[i] for i in me if me[i]==s],k) for s in sorted(set(me.values()))]+[d[py]]
        result.append(dict(model=model,mode=typ,scope='ME2_8',n=n,**avg(z,k)))
 return result
def mk3(x):
 y=dict(x)
 for k in ['SQ','RQ','AP50','AP75','F1_50','F1_75']:
    if k+'_3D' in x:y[k]=x[k+'_3D']
 y.update(IoU3D=x['Dice3D']/(2-x['Dice3D']),MAE=abs(x['FP']-x['FN']))
 return {k:y[k] for k in k3}

import fcntl,subprocess
g=sys.argv[1]
host=os.uname().nodename
assert g in ('1','2','3') and host in ('mira-4090-7','mira-4090-8')
work=r/'bf26'
def publish():
    with (work/'summary.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        detail=[];combined=[]
        for m in ['FG1_CleanC0_100k_10k_at2k','FG1_BF26_6k','FG1_BF26_10k']:
            d={};p={}
            for k in mb|set(me)|{py}:
                path=a/'volumes'/(m+'_'+k)/'done.json'
                if not path.exists():continue
                v=read(path);d[k]=dict(n=v['n'],**mk3(v));p[k]=v
                for typ,z,ks in [('3D',d[k],k3),('2D',p[k],ck)]:
                    detail.append(dict(model=m,mode=typ,volume=k,n=v['n'],spacing=v['spacing'],source=v['provenance'],**{j:z[j] for j in ks}))
            combined+=pools(m,'3D',d)+pools(m,'2D',p)

        save(work/'per_volume.csv',detail)
        report('FG1_TRAJECTORY26','Clean-C0 FG1 D4 2k / 6k / 10k',combined,f'{len(detail)//2}/51 volumes. 6k FP16, then BF16 with restored SGD momentum and epoch schedule. Augmentation stream reseeded. Fixed D4, no external tuning.')
        if len(detail)==102:(work/'ALL_DONE').touch()
def query(q):return subprocess.check_output(['nvidia-smi','-i',g,q,'--format=csv,noheader,nounits'],text=True).strip()
keys=[py] if host.endswith('-7') else sorted(mb|set(me))
for m in ('FG1_BF26_6k','FG1_BF26_10k'):
    while m.endswith('10k') and not (r/m/'DONE.json').is_file():time.sleep(45)
    for k in keys:
        d=a/'volumes'/(m+'_'+k)
        d.mkdir(exist_ok=True)
        with (d/'worker.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
            except BlockingIOError:continue
            if (d/'done.json').exists():continue
            while int(query('--query-gpu=memory.used'))>=500 or query('--query-compute-apps=pid') or int(next(t for t in open('/proc/meminfo') if t.startswith('MemAvailable')).split()[1])<(350 if k==py else 135)*1024**2:time.sleep(45)
            print(time.ctime(),'START',m,k,flush=True)
            with (d/'run.log').open('a') as stream:
                ret=subprocess.call(['bash','rescue_start.sh',g,'eval26.py',m,k],stdout=stream,stderr=stream)
            print(time.ctime(),'EXIT',m,k,ret,flush=True)
            if not ret:publish()
publish()
