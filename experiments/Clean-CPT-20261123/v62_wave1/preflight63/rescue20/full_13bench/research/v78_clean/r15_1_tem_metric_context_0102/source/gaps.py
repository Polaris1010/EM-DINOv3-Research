from core import *
from statistics import mean
a=tab('f3/per_image.csv');b=tab('f3/pq_dimension.csv')
v=next(r for r in b if r['model']=='MitoNet-ZS');print(v)
orig=tab(R/'tem/per_image.csv')
zs=[x for x in orig if x['model']=='MitoNet-ZS']
old=tab(B.parents[7]/'mb1_official_benchmark_20261015/MB1_per_image_metrics.csv')
hist={q['image_id']:float(q['dice']) for q in old if q['dataset_id']=='7' and q['run_id']=='O'}
print(len(hist),list(hist.items())[:1])
print(mean(float(q['Dice']) for q in zs),mean(float(q['IoU']) for q in zs))
paper={'c_elegans':[604,483,325,318,194,376],'fly_brain':[902,940,885,887,794,831],'hela_cell':[791,728,503,573,336,571],'glycolytic_muscle':[840,682,601,518,430,557],'salivary_gland':[103,36,8,18,4,22],'lucchi_pp':[871,879,879,784,784,783],'TEM':[717,763,682,654,559,670]}
cells=[];gaps=[];volume=[];contract=[]
for k,p in paper.items():
 if k=='TEM':
  d={f:mean(float(q[f]) for q in zs) for f in ['IoU','F1_50','F1_75','SA50','SA75','PQ','Dice']}
  d['AP50']=d['SA50'];d['AP75']=d['SA75']
  path=R/'tem/per_image.csv'
 else:
  q=read(R/'rows'/('MitoNet-ZS_'+k+'.json'))
  path=Path(q['src']);assert sha(path)==q['sha']
  d=read(path);d['IoU']=d['IoU3D'];d['PQ']=d['PQ3D']
  assert abs(d['PQ']-d['SQ']*d['RQ'])<1e-8
  assert abs(d['F1_50']-2*d['TP']/(2*d['TP']+d['FP']+d['FN']))<1e-8
  volume.append(dict(case=k,model='MitoNet-ZS',PQ=d['PQ'],M4='NOT_RECONSTRUCTIBLE',reason='no locked 3D instance partition, TEM-format slice cache is a different inference',**{f:d.get(f) for f in ('TP','FP','FN','IoU','F1_50','F1_75','AP50','AP75','mSA','Dice3D')}))
 for j,(f,val) in enumerate(zip(['IoU','F1_50','F1_75','AP50','AP75','PQ'],p)):
  w=d[f]
  sig='DIFFERENT_PROTOCOL' if k!='TEM' else 'UNKNOWN'
  cells.append(dict(paper='Conrad & Narayan Cell Systems 2023',doi='10.1016/j.cels.2022.12.006',table='Table 1',row=k,column=f,method='MitoNet v1 ZS',weight=next(r['checkpoint'] for r in tab(R/'manifest.csv') if r['model']=='MitoNet-ZS'),input='100 independent images' if k=='TEM' else '3D',rule='foreground IoU' if j==0 else 'local threshold Jaccard TP/(TP+FP+FN), paper AP identity unverified' if j in [3,4] else 'local F1 2TP/(2TP+FP+FN)' if j in [1,2] else 'sum matched IoU / half sum of instance counts',threshold=75 if j in [2,4] else 50 if j else None,unit='fraction',P=val/1000,precision=.0005,L=w,P_minus_L_pp=(val/1000-w)*100,O=None,source=sha(path),status=sig))
 print(k,*(round(x['L'],5) for x in cells[-6:]))
for s in ['TEM','MB-1-3D6']:
 c=[r for r in cells if (r['row']=='TEM')==(s=='TEM') and r['column']=='PQ']
 P=mean(r['P'] for r in c);L=mean(r['L'] for r in c)
 gaps.append(dict(group=s,P=P,L=L,gap_pp=100*(P-L),verified_O_L_pp=None,remaining_P_O_pp=None,unattributed_total_pp=100*(P-L),dimension_effect_pp=0 if s=='TEM' else None,pool_sensitivity_pp=(float(v['M3'])-L)*100 if s=='TEM' else None,status='O UNKNOWN, do not subtract sensitivities'))
write('f3/paper_cells.csv',cells);write('f3/gap_decomposition.csv',gaps);write('f3/per_volume.csv',volume)
write('f3/top_gaps.csv',sorted([c for c in cells if c['column']=='PQ' and c['row']!='TEM'],key=lambda r:-abs(r['P_minus_L_pp']))[:5])
write('f3/metric_contract.csv',[dict(key=k,protocol=p,status=s) for k,p,s in [
('M0','R15 per-image native IDs, valid domain, integer 100*I>=threshold*U, max cardinality, tie via CSR, no size filtering, double-empty flagged NA','PASS TEM'),
('M1','independent structured integer pairs, sorted disjoint matching, compare accepted IDs, ten thresholds in 5-point steps, mSA mean Jaccard of counts','PASS TEM'),
('M2','H x W vs 1 x H x W, same plane, integer contingency and accepted pairs','PASS TEM'),
('M3','pool per-image counts and IoU sums after namespace-independent matching','DIAGNOSTIC'),
('M4','mean of defined slices, same-ID and four-connected islands, empty planes counted separately','DIAGNOSTIC only where 3D partitions retained'),
('M5','strict >0.5 and split4 only diagnostic. ignore/crowd not supplied TEM, no added edge exclusion, GT size cutoff, filtering or confidence. AP formula unverified','APPROX'),
('M6','author mask + original scorer unavailable','NOT_RECONSTRUCTIBLE')]])
print(gaps)
if set(hist)=={x['case'] for x in zs}:
 diff=[dict(case=x['case'],old=hist[x['case']],now=x['Dice'],error=abs(hist[x['case']]-float(x['Dice']))) for x in zs]
 write('f3/old_dice.csv',diff);print('historic Dice',mean(hist.values()),max(x['error'] for x in diff))

