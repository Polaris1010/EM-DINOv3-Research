from pathlib import Path
import os,json,sys,subprocess,time,fcntl,statistics as st,csv
r=Path("rescue20")
e=r/"external22"
models=['N0','N2','FG1_C00_30k','FG1_CleanC0_100k_2k','FG1_CleanC0_100k_10k']
items=[x for x in json.loads(Path('../../routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text()) if x['split']=='test' and x['dataset'] in ('MB1','ME2') and x['volume_id']!='ME2-Pyra']
assert len(items)==16
keys=[i['volume_id'] for i in items]
mb={i['volume_id'] for i in items if i['dataset']=='MB1'}
assert len(mb)==6
def read(p):return list(csv.DictReader(p.open()))
def mean(rr,cols):return {k:st.mean(float(x[k]) for x in rr) for k in cols}
k2='dice iou PQ AP50 AP75 F1_50 F1_75 MAE'.split()
k3='Dice3D PQ3D SQ_3D RQ_3D AP50_3D AP75_3D F1_50_3D F1_75_3D Merge Split FP_lt1000 TP FP FN'.split()
def summary():
 with (e/'report.lock').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    old={p.parent.name:read(p) for p in sorted(r.glob('bench/*/results/*/summary.csv'))}
    ref=read(Path('../../../../frontier_baselines_20261202/frontier_summary.csv'))
    for tag in ['mitonet3d','microsam2-apg']:
        old[tag]=[x for x in ref if x['model']==tag]
    runs=[json.loads(p.read_text()) for p in sorted(e.glob('*/done.json'))]
    assert len({(x['model'],x['volume']) for x in runs})==len(runs)
    md=['# External D4 and matched slice evaluation',f'Completed model-volumes {len(runs)}/80. Only complete scopes enter means.',
        'MB1 6 volumes, TEM-100 excluded. ME2 10 volumes, Pyra excluded. Han24 valid masks applied at scoring. Equal volume weights. 2D values average slices inside each volume. 3D counts are means per volume.',
        'D4 fixed fg > .60, seed > .95, boundary < .50, minimum seed 20, minimum object 64. No external threshold selection. Merge and split count multi-ID overlaps. Small FP counts unmatched predictions under 1000 voxels. AP is TP/(TP+FP+FN).',
        'Head D uses separate foreground and instance outputs. D4 semantic masks use reconstructed IDs > 0. Joint includes ME2 training data. Historical microsam2-apg is the slice pipeline. MB1 spacing uses historical 3B values with provisional Z provenance. ME2 spacing uses native Zarr metadata.']
    totals=[]
    for split,count in [('mb1',2495),('me2',5102)]:
        target=mb if split=='mb1' else set(keys)-mb
        result=[]
        for name,rr in old.items():
            rows=[x for x in rr if x['split']==split and x['group'] in target]
            assert {x['group'] for x in rows}==target and len(rows)==len(target) and sum(int(x['n']) for x in rows)==count,(name,split,[x['group'] for x in rr])
            result.append(dict(model=name,split=split,n=count,**mean(rows,k2)))
        for name in models:
            rows=[x for x in runs if x['model']==name and x['split']==split]
            if len(rows)!=len(target):continue
            assert {x['volume'] for x in rows}==target and sum(x['n'] for x in rows)==count
            result.append(dict(model=name,split=split,n=count,**mean(rows,k2+k3)))
        totals+=result
        for title,ks in [('Matched 2D',k2),('Native D4 3D',k3)]:
            md+=['',f'## {split} {count} planes | {title}','','|model|'+'|'.join(ks)+'|','|---|'+'---|'*len(ks)]
            for a in result:
                if ks[0] in a:md+=['|'+a['model']+'|'+'|'.join(f'{a[k]:.5f}' for k in ks)+'|']
    for suff,rows in [('.csv',totals),('_by_volume.csv',runs)]:
        if not rows:continue
        p=r/('FULL_3D_VS_2D_COMPARISON'+suff)
        t=e/'next.csv'
        with t.open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for a in rows for k in a)));w.writeheader();w.writerows(rows)
        t.replace(p)
    t=e/'next.md';t.write_text('\n'.join(md)+'\n');t.replace(r/'FULL_3D_VS_2D_COMPARISON.md')
    print('Summary',len(runs),flush=True)
    if len(runs)==80:(e/'ALL_DONE.READY').touch()
def worker(gpu):
 assert os.uname().nodename=='mira-4090-5' and gpu in '0123' and len(gpu)==1
 import math
 order=sorted(items,key=lambda i:-math.prod(i['native_shape'])*math.prod(i['spacing_zyx_nm']))
 while not (e/'ALL_DONE.READY').exists():
    wait=False
    for name in models:
        if name.startswith('FG1') and not (r/name/'DONE.json').exists():
            wait=True;continue
        for i in order:
            key=i['volume_id'];d=e/(name+'_'+key)
            if (d/'done.json').exists() or (d/'error').exists():continue
            d.mkdir(exist_ok=True)
            with (d/'lock').open('a') as l,(e/'big.lock').open('a') as big:
                try:
                    fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    if key=='salivary_gland':fcntl.flock(big,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:wait=True;continue
                if (d/'done.json').exists() or (d/'error').exists():continue
                def query(q):return subprocess.check_output(['nvidia-smi','-i',gpu,q,'--format=csv,noheader,nounits'],text=True).strip()
                if int(query('--query-gpu=memory.used'))>=500 or query('--query-compute-apps=pid') or int(next(x for x in open('/proc/meminfo') if x.startswith('MemAvailable')).split()[1])<135*1024**2:
                    wait=True;break
                print(time.ctime(),'START',name,key,flush=True)
                with (d/'eval.log').open('a') as log:
                    code=subprocess.call(['bash','rescue_start.sh',gpu,'external22.py',name,key],stdout=log,stderr=log)
                print(time.ctime(),'EXIT',name,key,code,flush=True)
                if code:(d/'error').write_text(str(code))
                else:summary()
    if not wait:break
    time.sleep(45)
if sys.argv[1]=='report':summary()
else:worker(sys.argv[1])
