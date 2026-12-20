"""Run on .98. Sessions are owned by the server, never signal upstream jobs."""
import os,sys,subprocess as sp,time,json,datetime,socket,csv,statistics
from pathlib import Path
assert socket.gethostname().split('.')[0]=='mira-4090-8'
here=Path(__file__).resolve().parent
os.chdir(here)
r=Path('rescue20')
kind=sys.argv[1]
assert kind in ('pq3d_diag','full_bench')
pq=kind=='pq3d_diag'
base=r/('pq_replay' if pq else 'bench')
base.mkdir(exist_ok=True)
report=r/('PQ3D_DIAG.md' if pq else 'FULL_BENCHMARK_SUMMARY.md')
vol=['jiang25_vol2','muller21_high_c1']
arms=['N0','N2','N3','FG1_C00_30k','FG1_C01-aug_30k']
bench=[('C00_30000','cem'),('C01-aug_30000','cem'),('C10-v2_10000','cem'),('C00_30000','joint'),('C10_30000','joint'),('C10_30000','cem'),('C11_30000','cem')]
def log(*args):print(datetime.datetime.now(datetime.timezone.utc).isoformat(),*args,flush=True)
def session(s):
    return sp.run(['tmux','has-session','-t','='+s],capture_output=True).returncode==0
def free(i):
    assert i in ([2,3] if pq else [0,1])
    def query(q):
        return sp.check_output(['nvidia-smi','-i',str(i),'--query-'+q,'--format=csv,noheader,nounits'],text=True,timeout=15).strip()
    try:return int(query('gpu=memory.used'))<500 and not query('compute-apps=pid')
    except Exception as e:log(e);return False
def waitfor(fn,desc):
    log('WAIT',desc)
    while not fn():time.sleep(45)
    log('READY',desc)
def ready():
    if pq:
        return not any(session(x) for x in ['bc_C00','bc_C01-aug']) and all((r/('N'+str(n)+'_'+k)/'READY').is_file() for n in range(4) for k in vol) and all((r/a/k/'READY').is_file() for a in arms[-2:] for k in vol)
    return not any(session(x) for x in ['joint13_C00','joint13_C10']) and all((r/'joint'/t/'eval/DONE').exists() for t in ['C00_30000','C10_30000'])
def stamp(j):
    name='_'.join(j)
    return base/(name+'.json') if pq else base/name/'complete.json'
def render():
    if pq:
        txt=['# PQ3D error decomposition','D4 replay checked against saved Dice3D and PQ3D. One-to-one IoU >= 0.5. Merge counts predictions overlapping multiple GT IDs, Split counts GT IDs overlapping multiple predictions (any positive overlap). Small FP columns use unmatched predictions below 1000 and 128 voxels. Means are volume-macro averages.','']
        rows=[]
        for a in arms:
            rr=[json.loads(stamp((a,k)).read_text()) for k in vol if stamp((a,k)).exists()]
            rows.extend(rr)
            if len(rr)==2:rows.append(dict(model=a,volume='mean',**{k:statistics.mean(x[k] for x in rr) for k in list(rr[0])[2:]}))
    else:
        txt=['# Matched Head D formal benchmarks','Gauss stride 120. Semantics use the original fixed foreground threshold. Instance settings are locked using 175 CEM validation examples, with 100 Jiang25 validation planes at equal domain weight for Joint. MB-1 uses seven groups and ME2 uses ten test volumes with valid masks. CEM validation includes tuning samples. HQ has no GT. Metric arms use manifest XY spacing where available, 5 nm on HQ and native RoPE for missing spacing.','']
        rows=[]
        for j in bench:
            if not stamp(j).exists():continue
            data={x['split']:x for x in json.loads(stamp(j).read_text())}
            row=dict(HeadD='_'.join(j))
            for s,n in [('mb1',2595),('me2',5102),('cem_validation',1424),('hq',20)]:
                assert int(data[s]['n'])==n
                for k in (['dice','PQ'] if s!='hq' else ['hole_ratio','square_holes']):row[s+'_'+k]=float(data[s][k])
            rows.append(row)
    if rows:
        txt+=['|'+'|'.join(rows[0])+'|','|'+'---|'*len(rows[0])]
        for x in rows:txt.append('|'+'|'.join(f'{v:.6f}' if isinstance(v,float) else str(v) for v in x.values())+'|')
        with report.with_suffix('.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    txt+=['',f'Completed {sum(stamp(j).exists() for j in jobs)}/{len(jobs)}.']
    for j in jobs:
        if not stamp(j).exists():txt.append('- '+' / '.join(j)+(' failed; see log' if j in failed else ' pending'))
    tmp=report.with_suffix('.tmp')
    tmp.write_text('\n'.join(txt)+'\n');tmp.replace(report)
jobs=[(a,k) for a in arms for k in vol] if pq else bench
failed=set()
active={}
log('START',kind,os.getpid(),len(jobs),'read-only inference')
render()
waitfor(ready,'BC pair + histD4 shared completion markers' if pq else 'joint13_C00 + joint13_C10 and both eval/DONE')
while True:
    for i,(p,j) in list(active.items()):
        if p.poll() is None:continue
        log('FINISH',i,j,p.returncode)
        if p.returncode or not stamp(j).exists():failed.add(j)
        del active[i]
        render()
    candidates=[j for j in jobs if j not in failed and not stamp(j).exists() and j not in [v[1] for v in active.values()]]
    if not candidates and not active:break
    if not pq:
        if not (r/'matched/C10-v2_10000/eval/DONE').exists():candidates=[j for j in candidates if j!=bench[2]]
        if not all(stamp(j).exists() or j in failed for j in bench[:2]):candidates=[j for j in candidates if j in bench[:2]]
    for i in ([2,3] if pq else [0,1]):
        if not candidates:break
        if i in active or not free(i):continue
        j=candidates.pop(0)
        with (base/('_'.join(j)+'.log')).open('a') as f:
            p=sp.Popen(['bash','rescue_start.sh',str(i),'relay_diag20.py' if pq else 'relay_bench20.py',*j],stdout=f,stderr=sp.STDOUT)
        active[i]=(p,j)
        log('RUN',i,p.pid,j)
    time.sleep(30)
render()
log('END',kind,failed)
if failed:sys.exit(1)
