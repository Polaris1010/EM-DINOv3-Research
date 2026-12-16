import csv,statistics
from pathlib import Path
D=Path(__file__).resolve().parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
results=read(D/'receipts/FOREGROUND_FP_FN_ORACLE.csv')
assert len(results)==len({(r['volume'],r['method']) for r in results})==51
pp={r['volume']:r for r in read(D.parent/'archive_v34/O5_FP_FN_BREAKDOWN.csv')}
rows=[]
for scope,n in [('ME2-10',10),('ME2-11',11),('Pyra',1)]:
    src=[r for r in results if r['scope'] in ({'me2'} if n==10 else ({'me2','Pyra'} if n==11 else {'Pyra'}))]
    keys={r['volume'] for r in src}
    assert len(keys)==n
    base=[]
    for k in keys:
        r=pp[k].copy();r['complete_fn']=r['missed'];base.append(r)
    mean=lambda a,k:statistics.mean(float(r[k]) for r in a)
    for method in ('PP3','OFP','OFN','O5'):
        a=base if method=='PP3' else [r for r in src if r['method']==method]
        assert len(a)==n
        for r in a:
            if 'unmatched_fp' not in r:
                r['unmatched_fp']=int(r['pred_instances'])-round(float(r['RQ'])*(int(r['pred_instances'])+int(r['gt_instances']))/2)
        vals={k:mean(a,k) for k in ('PQ3D','SQ','RQ','zero_fp','unmatched_fp','complete_fn')}
        rows.append(dict(scope=scope,method=method,volumes=n,**vals,**{f'delta_{k}':v-mean(base,k) for k,v in vals.items()}))
with (D/'FOREGROUND_ORACLE_ROLLUP.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
cols=('scope','method','PQ3D','SQ','RQ','zero_fp','unmatched_fp','complete_fn')
lines=['# Foreground intervention rollup','','Each result is an equal-volume mean. FP and FN counts are per volume. Zero-overlap FP and unmatched FP at IoU 0.5 use separate columns. Complete FN counts GT instances with zero overlap. The paired CSV gives differences against PP3. GT interventions are diagnostics.','','|Scope|Method|PQ3D|SQ|RQ|Zero-overlap FP|Unmatched FP|Complete FN|','|---|---|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append('|'+ '|'.join(f'{r[k]:.5f}' if isinstance(r[k],float) else str(r[k]) for k in cols)+'|')
(D/'FOREGROUND_FP_FN_ORACLE.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
