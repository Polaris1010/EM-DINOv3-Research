"""Recompute aggregate O5 changes from the stage-one scores and PP3 cache audit."""
import csv,json,statistics
from pathlib import Path

D=Path(__file__).resolve().parent
archive=D/'archive_v34'
with (archive/'O5_FP_FN_BREAKDOWN.csv').open() as f:
    pp3={r['volume']:r for r in csv.DictReader(f)}
with (D/'archive/02_CONTROLS.csv').open() as f:
    o5={r['volume']:r for r in csv.DictReader(f) if r['method']=='O5'}
assert set(pp3)==set(o5) and len(pp3)==17
mb={r['volume_id'] for r in json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text()) if r['dataset']=='MB1'}
py={k for k in pp3 if 'pyra' in k.lower()}
def score_o5(r):
    ap,pq=map(float,[r['AP50_3D'],r['PQ3D']])
    rq=2*ap/(1+ap)
    return pq,pq/rq if rq else 0,rq

def write(name,head,rows):
    (D/name).write_text(head+'\n\n'+'\n'.join(rows)+'\n',encoding='utf8')
report=['|Scope|n|PP3 zero-overlap FP|PP3 unmatched FP|PP3 completely missed GT|PP3 core FN ratio|PP3 PQ|O5 PQ|PP3 SQ|O5 SQ|PP3 RQ|O5 RQ|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for name,keys in [('MB1',mb),('ME2-10',set(pp3)-mb-py),('ME2-11',set(pp3)-mb),('Pyra',py)]:
    a=[pp3[k] for k in sorted(keys)]
    b=[score_o5(o5[k]) for k in sorted(keys)]
    vals=[statistics.mean(float(r[k]) for r in a) for k in ('zero_fp','unmatched_fp','missed')]
    vals+=[sum(int(r['internal_fn']) for r in a)/sum(int(r['core']) for r in a)]
    for i,k in enumerate(('PQ3D','SQ','RQ')):vals.extend((statistics.mean(float(r[k]) for r in a),statistics.mean(x[i] for x in b)))
    report.append(f'|{name}|{len(a)}|'+''.join(f'{v:.5f}|' for v in vals))
write('O5_FP_FN_BREAKDOWN.md', '# PP3 and O5 on the same 17 volumes\n\nCounts are means per volume. Core FN is pooled over valid GT interior voxels. The 17-volume CSV contains PP3 mask-derived errors and O5 score deltas. O5 final labels were not retained by the original code. The shared scratch array holds pre-link fragments from the last volume only. Zero-overlap FP, complete FN and fragment counts for O5 require regenerated final labels. OFP and OFN are pending.',report)
report=['|Arm|Volume|Dice3D|IoU3D derived|PQ3D|SQ|RQ|AP50|AP75|VI split|VI merge|Count MAE|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for name in ('A0','A05'):
    for f in sorted((archive/name).glob('screen*.json')):
        r=json.loads(f.read_text())
        pq,sq,rq=score_o5(r);d=r['Dice3D']
        vals=[d,d/(2-d),pq,sq,rq,*[r[k] for k in ('AP50_3D','AP75_3D','VI_split','VI_merge','MAE3D')]]
        report.append(f'|{name}|{f.stem[6:]}|'+''.join(f'{v:.5f}|' for v in vals))
write('07_STAGE2_SCREEN_SUMMARY.md','# 8k on two internal development volumes\n\nOriginal logs, smoke receipts, protocol JSON and per-volume metrics are in archive_v34. The scorer receipt lacks semantic intersection and marginal counts, so Precision and Recall require rescoring. PP3 fitting used the recorded fixed thresholds. The smoke stage repeated four windows in memory. The 8k stage repeatedly loaded new CEM/ME2 crops and generated flow targets, and A05 encoded four neighboring ME2 slices. Component-level timing and exact encoder invocation counts were not instrumented. The small equal-weight change and opposite per-volume directions do not isolate anisotropy.',report)
