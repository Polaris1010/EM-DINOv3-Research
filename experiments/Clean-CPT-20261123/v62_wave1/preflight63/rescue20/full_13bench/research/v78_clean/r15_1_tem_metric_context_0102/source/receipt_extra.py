from core import *
from statistics import mean
from collections import defaultdict
me={r['case_id']:'ME2-'+r['dataset'] for r in tab(R/'audit/release.csv') if r['split']=='test'}
sel=tab(R/'metrics/per_case.csv');extra=[]
for r in sel:
 if r['model'] not in ['MitoNet-ZS','MitoNet-FT','uSAM2-AIS']:continue
 p=R/'rows'/(r['model']+'_'+r['case']+'.json')
 q=read(p);src=Path(q['src']);assert sha(src)==q['sha'] and src.suffix=='.json'
 d=read(src)
 for k in ['TP','FP','FN']:assert int(r[k])==d[k]
 assert abs(d['SA50']-int(r['TP'])/(int(r['TP'])+int(r['FP'])+int(r['FN'])))<1e-8
 extra.append(dict(model=r['model'],case=r['case'],source=me.get(r['case'],'MB-1-3D6'),ref=q['sha'],IoU=d['IoU3D'],Dice=d['Dice3D'],SA50=d['SA50'],status='RECEIPT_ONLY'))
print(len(extra))
assert len(extra)==51
write('f4/native_recovered.csv',extra)
rows=[]
for r in tab('f4/paper_crosswalk.csv'):
 if r['method'] in ('MitoNet ZS','MitoNet FT'):
  m=r['method'].replace(' ','-');key='IoU' if r['metric']=='semantic IoU' else 'SA50'
  v=defaultdict(list)
  for x in extra:
   if x['model']==m and x['source']!='MB-1-3D6':v[x['source']].append(float(x[key]))
  assert len(v)==8
  h=100*(mean(mean(t) for t in v.values()) if r['source']=='Average' else mean(v[r['source']]))
  rows.append(dict(r,project_metric=key,project_pct=h,display_gap_pp=float(r['published_pct'])-h,label='DIAGNOSTIC native receipt vs published source column. No same-partition author rerun.'))
assert len(rows)==36
write('f4/me2_native_crosswalk.csv',rows)
print([(x['method'],x['project_metric'],round(x['project_pct'],3),x['published_pct']) for x in rows if x['source']=='Average'])
w=tab('f3/m5_diagnostic.csv')
write('f3/m5_top5.csv',[dict(r,cause='SQ denominator epsilon only' if abs(float(r['epsilon_only'])-float(r['wheel']))<1e-10 else 'assignment plus epsilon') for r in sorted([x for x in w if x['model']=='MitoNet-ZS'],key=lambda r:-abs(float(r['sensitivity_pp'])))[:5]])
v=tab('f4/r15_recomputed.csv')
out=[]
for t in ['uSAM2-AIS','uSAM2-APG']:
 for a in [q for q in v if q['method']==t and q['dataset'] in ('ME2-11','MB-1-3D6','TEM-100') and q['metric'] in ('PQ','mSA','Dice')]:
  out.append(dict(a,paper='NOT_REPORTED',note='R15 value only'))
write('f4/microsam_local.csv',out)
print(len(out))
for f in ('R14','R15'):
 q=read(R/'archive'/(f+'.json'));assert not q['remote']
write('audit/local_history.csv',[dict(archive=f,checked='git log -2 --format=%H, offline, local only',**read(R/'archive'/(f+'.json'))) for f in ['R14','R15']])
print(sum(a['model']=='IB-16' for a in tab('f5/cache_decisions.csv')))

