import csv,json,time,statistics as st
from pathlib import Path
root=Path('rescue20')
ks=['jiang25_vol2','muller21_high_c1']
models=['N2','FG1_mid2k25','FG1_CleanC0_100k_10k_at6k']
dirs={(m,k):root/'post21'/(m+'_'+k) for m in models for k in ks}
for _ in range(720):
    if all((p/'COMPLETE').exists() for p in dirs.values()):break
    for p in root.glob('fg*k25*.log'):
        if 'Traceback (most recent call last)' in p.read_text(errors='replace'):raise RuntimeError(str(p))
    time.sleep(15)
else:raise TimeoutError()
rows={}
for (m,k),p in dirs.items():
    for r in csv.DictReader((p/'metrics.csv').open()):
        if float(r['fg'])!=.6 or float(r['seed'])!=.95:continue
        v=int(float(r['filter_nm3']))
        if not v and m==models[1]:
            ref=json.loads((p.parent/('FG1_CleanC0_100k_10k_at2k_'+k)/'D4_full.json').read_text())
            assert abs(float(r['PQ3D'])-ref['PQ3D'])<1e-8
        rows[m,k,v]={a:float(b) for a,b in r.items() if a not in ('model','volume') and not a.startswith('delta_')}
lines=['# FG1 Clean-C0 100k | 10k schedule interrupted after 6000 updates','',
'Internal validation only. D4 seed 0.95, foreground 0.60. Additional physical filtering in nm³. No per-model threshold selection. Macro = equal volume weights. FG1 2k uses the same 10k trajectory.','',
'Attempt 6001 was the only skipped step. Finite loss 0.299944, scale doubled to 524288. At 6000 loss -0.732055, scale 262144, first projection gradient norm 0.013640. Global norm unavailable. Clip norm 12 was already enabled. No resume.','',
'Checkpoint SHA256 '+(dirs[models[2],ks[0]]/'verified.sha256').read_text(),'',
'|nm³|Volume|Model|Dice|PQ|SQ|RQ|FP|FN|ΔPQ vs 2k|ΔRQ vs 2k|ΔPQ vs N2|ΔRQ vs N2|','|---|---|---|---|---|---|---|---|---|---|---|---|---|']
out=[]
for v in [0,1000000,4000000,9000000]:
    for m in models:
        rows[m,'mean',v]={a:st.mean(rows[m,k,v][a] for k in ks) for a in rows[m,ks[0],v] if a not in ('voxel_nm3','extra_min_voxels')}
    for k in ks+['mean']:
        for m,label in zip(models,['N2','FG1-2k','FG1-6k']):
            r=rows[m,k,v]
            delta={a+'_vs_'+n:r[a]-rows[b,k,v][a] for b,n in [(models[1],'2k'),(models[0],'N2')] for a in ['PQ3D','RQ']}
            out.append(dict(model=label,volume=k,**r,**delta))
            lines.append(f'|{v}|{k}|{label}|'+''.join(f'{r[a]:.5f}|' for a in ['Dice3D','PQ3D','SQ','RQ','FP','FN'])+''.join(f'{x:+.5f}|' for x in delta.values()))
with (root/'FG1_6K_DIAGNOSIS.csv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
(root/'FG1_6K_DIAGNOSIS.md').open('x').write('\n'.join(lines)+'\n')
print('COMPLETE',flush=True)
