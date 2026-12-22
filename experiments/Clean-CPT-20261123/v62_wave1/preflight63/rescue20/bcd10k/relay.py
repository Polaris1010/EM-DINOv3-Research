"""Local .95 pipeline; triggers on training process exits, never changes historical artifacts."""
from decode import R,models,val,grid,py,B,dump,read
from join import join
from audit import check
import subprocess,os,sys,threading,time,concurrent.futures,csv,statistics as st,hashlib
assert os.uname().nodename=='mira-4090-5'
def idle(g):
    def smi(q):
        return subprocess.check_output(['nvidia-smi','-i',str(g),q,'--format=csv,noheader,nounits'],text=True).strip()
    return int(smi('--query-gpu=memory.used'))<500 and not smi('--query-compute-apps=pid')
def memory():
    return int(next(x for x in open('/proc/meminfo') if x.startswith('MemAvailable:')).split()[1])/1024**2
def job(g,n,k):
    internal=k in val
    d=R/('internal' if internal else 'external')/n/k
    d.mkdir(parents=True,exist_ok=True)
    if (d/('READY' if internal else 'done.json')).exists():return
    if not internal:assert (R/'bcd_internal_lock.json').is_file()
    floor=405 if k==py else 180 if k=='salivary_gland' else 85
    while not idle(g) or memory()<floor:
        print('deferred for idle GPU or available RAM',g,n,k,memory(),flush=True)
        threading.Event().wait(90)
    print('predict',g,n,k,time.ctime(),flush=True)
    with (d/'predict.log').open('a') as f:
        subprocess.run(['bash','run27.sh',str(g),str(R/'predict.py'),n,k],stdout=f,stderr=f,check=True)
def search(pair):
    n,k=pair
    with (R/'internal'/n/k/'grid.log').open('a') as f:
        subprocess.run([sys.executable,'-Bu',str(R/'decode.py'),n,k],stdout=f,stderr=f,check=True)
def lock():
    rows=[]
    for i,t in enumerate(grid):
        q=[read(R/'internal'/n/k/f'grid_{i}.json') for n in models for k in val]
        assert all(row['volume'] in val and row['thresholds']==list(t) for row in q)
        rows.append(dict(index=i,thresholds=t,pq=st.mean(r['PQ3D'] for r in q),detail=q))
    win=max(rows,key=lambda x:x['pq'])
    data=dict(models=models,volumes=val,min_seed_vox=20,min_size_nm3=15000000,
              order=['t_fg','t_c','t_d','t_mask'],objective='unweighted model and volume mean PQ3D, first grid point breaks ties',
              grid_scores=[r['pq'] for r in rows],**win)
    path=R/'bcd_internal_lock.json'
    if path.exists():assert read(path)['index']==win['index']
    else:dump(path,data)
    return read(path)
def report(names,settings):
    lines=['# U3D-BCD 10k','Single seed 20261015. Retrospective, non-blind. Four models share the validation-only optimum on Jiang25 and Müller. Physical minimum 15,000,000 nm³ using the archived spacing metadata. Historical MB-1 spacing limitations still apply.','Thresholds (foreground, contour, distance, mask) '+str(settings['thresholds'])+'; min seed 20.','## Internal validation','|Model|Volume|Dice3D|PQ3D|SQ|RQ|','|---|---|---:|---:|---:|---:|']
    rows=settings['detail'].copy()
    for r in rows:lines.append('|{model}|{volume}|{Dice3D:.5f}|{PQ3D:.5f}|{SQ:.5f}|{RQ:.5f}|'.format(**r))
    lines+=['','## N2 contact pairs bridged by a single seed']
    for r in rows:
        if 'cross_rate' in r:lines.append('- '+r['volume']+' %d/%d (%.2f%%), D4 %.2f%%'%(r['cross_pairs'],r['contact_pairs'],r['cross_rate']*100,32.38 if r['volume']==val[0] else 79.32))
    lines+=['','## External volume means','|Model|Set|Dice3D|PQ3D|SQ|RQ|AP50|AP75|','|---|---|---:|---:|---:|---:|---:|---:|']
    for n in names:
        group={k:read(R/'external'/n/k/'done.json') for k in keys}
        rows.extend(group.values())
        for scope,v in [('MB1_6',mb),('ME2_10',me),('ME2_11',list(me)+[py]),('Pyra',[py]),('ME2_8',None)]:
            def mean(metric):
                if v is not None:return st.mean(group[k][metric] for k in v)
                return st.mean([group[py][metric]]+[st.mean(group[k][metric] for k in me if me[k]==a) for a in sorted(set(me.values()))])
            lines.append('|'+n+'|'+scope+'|'+'|'.join('%.5f'%mean(m) for m in ['Dice3D','PQ3D','SQ','RQ','AP50','AP75'])+'|')
    with (R/'metrics.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        w.writeheader();w.writerows(rows)
    (R/'metrics.tmp').replace(R/'bcd10k_per_volume.csv')
    (R/'report.tmp').write_text('\n\n'.join(lines[:3])+'\n\n'+'\n'.join(lines[3:])+'\n')
    (R/'report.tmp').replace(R/'BCD10K_SUMMARY.md')
def execute():
    print('training process barrier',sys.argv[1:],flush=True)
    assert len(sys.argv)==5
    for n,pid in zip(models,sys.argv[1:]):
        if not (R/n/'DONE.json').is_file():join(pid)
        assert read(R/n/'DONE.json')['actual']==10000
        assert all((R/n/f'iteration_{s}.pth').exists() for s in [2000,6000,10000])
    check(10000,True)
    def internal(g):
        for k in val:job(g,models[g],k)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(internal,range(4)))
        list(pool.map(search,[(n,k) for k in val for n in models]))
    settings=lock()
    print('locked',settings['thresholds'],settings['pq'],flush=True)
    def batch(names):
        tasks=[(n,k) for k in keys if k not in (py,'salivary_gland') for n in names]
        def worker(g):
            for n,k in tasks[g::4]:job(g,n,k)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(worker,range(4)))
        # Large arrays run alone to bound total host memory.
        for k in ['salivary_gland',py]:
            for n in names:job(next((g for g in range(4) if idle(g)),0),n,k)
    batch(models)
    report(models,settings)
    extra=tuple(n.replace('_10k','_6k') for n in models[2:])
    if all(idle(i) for i in range(4)):
        batch(extra)
        report(models+extra,settings)
    (R/'ALL_DONE').touch(exist_ok=False)
me={x['id']:x['me2'] for x in read(B.parent/'MitoVerse_data/splits/mitoem2.0.json')['volumes'] if x['split']=='test'}
mb='c_elegans fly_brain glycolytic_muscle hela_cell lucchi_pp salivary_gland'.split()
keys=mb+sorted(me)+[py]
assert len(keys)==17 and len(set(me.values()))==7
if __name__=='__main__':execute()
