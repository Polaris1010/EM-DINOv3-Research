"""Rebuild MB-1 tables using score receipts only. No access to predictions or images."""
from pathlib import Path
import csv, math, statistics
here = Path(__file__).resolve().parent
out = here.parent
old = out.parent / 'r15_me2_mb1_full_0101'

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (out / name).open("w", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f, rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

metrics = ['PQ','mSA','Dice']
methods = ['MitoNet-PaperSpec','IB','ZIB','uSAM2-AIS','uSAM2-APG']
units = ['MB-1-3D6','TEM-100','MB-1-All7']
historical = [read(old/p) for p in ('metrics/mb1_3d6.csv','tem/summary.csv','metrics/mb1_all7.csv')]
vol = [v for v in read(old/'metrics/per_case.csv') if v['dataset']==units[0]]
img = read(old/'tem/per_image.csv')
mitov = [v for v in read(out/'per_volume.csv') if v['mode'] in ('C2','STAR')]
mitoi = [v for v in read(out/'per_image.csv') if v['mode']=='T1']
assert [v['case'] for v in mitov if v['mode']=='C2']==['c_elegans']
cases={'c_elegans','fly_brain','glycolytic_muscle','hela_cell','lucchi_pp','salivary_gland'}
tem = {i['image_id'] for i in read(old/'tem/manifest_100.csv')}
assert len(tem)==100
evidence,summary,checks=[],[],[]
def avg(a): return math.fsum(a)/len(a)
def compare(test, observed, expected, eps=1.e-10):
    e=abs(observed-expected)
    assert e <= eps, (test, observed, expected)
    checks.append(dict(test=test,observed=observed,expected=expected,abs_error=e))

denom={}
for model in methods:
    own=model in ('IB','ZIB')
    seeds=[20261015,20261016,20261017] if own else [None]
    profile=['R7-V0','R7-2D-V0'] if own else (['C2 + STAR','T1'] if model==methods[0] else ['native']*2)
    for seed in seeds:
        def select(records, view):
            return [i for i in records if i['arm']==model and i['view']==view and (not own or int(i['seed'])==seed)]
        volumes,images=(mitov,mitoi) if model==methods[0] else (select(vol,profile[0]),select(img,profile[1]))
        for records,ids in [(volumes,cases),(images,tem)]:
            assert len(records)==len(ids) and {i['case'] for i in records}==ids
            for i in records:
                g=int(i['GT'])
                assert denom.setdefault(i['case'],g)==g
                assert g==int(i['TP'])+int(i['FN']) and int(i['pred'])==int(i['TP'])+int(i['FP'])
                assert all(0<=float(i[f])<=1 for f in metrics)
                assert abs(avg([float(i['SA'+str(t)]) for t in range(50,100,5)])-float(i['mSA']))<1e-10
                if i['matched_iou']:
                    assert abs(2*float(i['matched_iou'])/(g+int(i['pred']))-float(i['PQ']))<1e-10
                else:
                    assert model=='uSAM2-AIS' and records is volumes
                    assert abs(float(i['SQ'] or 0)*int(i['TP'])*2/(g+int(i['pred']))-float(i['PQ']))<1e-10
        row=[dict(method=model,seed=seed or '',unit=u,profile=pr) for u,pr in zip(units,profile+[' / '.join(profile)])]
        for f in metrics:
            v=[float(i[f]) for i in volumes]
            t=[float(i[f]) for i in images]
            row[0][f]=avg(v)
            row[1][f]=avg(t)
            row[2][f]=avg(v+[row[1][f]])
            compare(f'All7/{model}/{seed}/{f}',row[2][f],(6*row[0][f]+row[1][f])/7)
        evidence.extend(row)
    for idx,u in enumerate(units):
        data=[i for i in evidence if i['method']==model and i['unit']==u]
        assert len(data)==len(seeds)
        entry=dict(method=model,unit=u,profile=data[0]['profile'],n=len(seeds))
        if model!=methods[0]:
            targets=[i for i in historical[idx] if i['arm']==model and i['view']==profile[idx==1]]
            assert len(targets)==1
        for f in metrics:
            arr=[r[f] for r in data]
            entry[f]=avg(arr)
            entry[f+'_sd']=statistics.stdev(arr) if own else ''
            if model!=methods[0]:
                for k in ([f,f+'_sd'] if own else [f]):
                    compare('/'.join((model,u,k)),entry[k],float(targets[0][k]))
        summary.append(entry)
write('mb1_fair_comparison.csv',summary)
write('mb1_fair_by_seed.csv',evidence)
write('mb1_fair_checks.csv',checks)
doc=['# MB-1 fixed-protocol comparison','','R15.2 MitoNet v1 uses the STAR Methods adapter with C2 on C. elegans and the prespecified parameters on the other five volumes. TEM uses T1 for all 100 images. The exact publication implementation is unverified. The original R15 results remain separate. IB and ZIB use R7-V0 and R7-2D-V0. The two μSAM2 entries retain their native postprocessing.','','Each entry uses the same case list, ground-truth counts and full-sample scoring definitions. Training exposure, model input context and computational budgets differ. These results come from previously examined benchmarks. The comparisons are descriptive. For the six AIS volumes, only the historical scoring receipts could be verified. PQ was checked using SQ and the integer counts.','','Three downstream seeds are reported as mean ± sample standard deviation for IB and ZIB. Single-weight baselines have one score. The six 3D volumes include salivary gland. TEM scores are means over 100 independently scored 2D images. All7 gives each 3D volume one vote and all TEM images together one vote. It is a project-defined mixed-dimensional average. All aggregation precedes rounding.','']
for u in units:
    doc.extend(['## '+u,'','| Method | PQ | mSA | Dice |','|---|---:|---:|---:|'])
    rows=[i for i in summary if i['unit']==u]
    for i in rows:
        def val(f):
            s=f"{i[f]:.4f}"+(f" ± {i[f+'_sd']:.4f}" if i['n']==3 else '')
            return '**'+s+'**' if max(j[f] for j in rows)==i[f] else s
        doc.append('| '+' | '.join([i['method']]+[val(f) for f in metrics])+' |')
    doc.append('')
doc.extend(['## Reading the results','','Bold indicates the highest observed mean for the stated metric. The ordering does not establish statistical significance. The main method remains IB. ZIB is an extension. The 3D and 2D columns should be considered separately when interpreting All7.','','[MitoNet Table 1 and STAR Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC9883049/) · [Per-seed results](mb1_fair_by_seed.csv) · [Numeric cross-checks](mb1_fair_checks.csv)'])
(out/'MB1_FAIR_COMPARISON.md').write_bytes(('\n'.join(doc)+'\n').encode())
print('\n'.join(doc[8:-4]))
print('Checks',len(checks),'Max absolute error',max(r['abs_error'] for r in checks))

