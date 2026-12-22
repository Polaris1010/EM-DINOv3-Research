from pathlib import Path
import csv,json,statistics as st
r=Path(__file__).resolve().parent/'rescue20'
def read(p):return json.loads(p.read_text())
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
keys='dice iou PQ SQ RQ AP50 AP75 F1_50 F1_75 MAE'.split()
out=[{k:float(v) if k not in ('model','scope') else v for k,v in row.items() if v} for row in rows(r.parent/'metrics2d21.csv')]
assert len(out)==30
for n in 'N0 N1 N2 N3 FG1_C00_30k FG1_C01-aug_30k'.split():
 pair=[]
 for v in ['jiang25_vol2','muller21_high_c1']:
    a=read((r/(n+'_'+v) if n.startswith('N') else r/n/v)/'D4.json')
    m=a['gt_instances']+a['pred_instances']
    b=dict(Dice3D=a['Dice3D'],PQ3D=a['PQ3D'])
    for t in ['50','75']:
        ap=a['AP'+t+'_3D'];tp=round(ap*m/(1+ap))
        assert abs(ap-tp/(m-tp))<1e-9
        b['AP'+t]=ap;b['F1_'+t]=2*tp/m
    b['RQ']=b['F1_50'];b['SQ']=b['PQ3D']/b['RQ']
    b.update(TP=round(b['RQ']*m/2),MAE=a['MAE3D'])
    b.update(FP=a['pred_instances']-b['TP'],FN=a['gt_instances']-b['TP'],Merge=round(a['False_Merge_Rate']*a['pred_instances']),Split=round(a['False_Split_Rate']*a['gt_instances']))
    file=r/'pq_replay'/(n+'_'+v+'.json')
    if file.exists():b['FP_lt1000']=read(file)['FP_lt1000']
    pair.append(b);out.append(dict(model=n,scope=v,**b))
 out.append(dict(model=n,scope='D4',**{k:st.mean(x[k] for x in pair) for k in pair[0] if k in pair[1]}))
k3='Dice3D PQ3D SQ RQ AP50 AP75 F1_50 F1_75 MAE TP FP FN Merge Split FP_lt1000'.split()
md=['# Full metrics | Wave 3 and prior baselines','MB1 seven groups incl. TEM-100, ME2 ten volumes excluding Pyra. 2D scores. D4 uses two internal volumes, equal means. AP = TP/(TP+FP+FN), F1 computed per volume. Small FP: unmatched below 1000 voxels. Merge/split count any multi-ID overlap. NA means pending replay.']
for scope in ['mb1','me2','D4','jiang25_vol2','muller21_high_c1']:
 cols=['model']+(keys if scope in ('mb1','me2') else k3)
 md+=['','## '+scope,'','|'+'|'.join(cols)+'|','|'+'---|'*len(cols)]
 for x in out:
    if x['scope']==scope:md.append('|'+'|'.join(f'{x[k]:.4f}' if k in x and isinstance(x[k],float) else str(x.get(k,'NA')) for k in cols)+'|')
with (r/'FULL_METRICS_WITH_AP.csv').open('w',newline='') as fp:
 w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(['model','scope']+keys+k3)));w.writeheader();w.writerows(out)
(r/'FULL_METRICS_WITH_AP.md').write_text('\n'.join(md)+'\n')
