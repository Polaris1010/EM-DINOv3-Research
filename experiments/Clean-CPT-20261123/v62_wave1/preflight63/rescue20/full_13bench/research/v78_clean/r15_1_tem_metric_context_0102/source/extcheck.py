from core import *
from statistics import mean,stdev
from collections import Counter,defaultdict
import re
M=R/'metrics';P=R/'paper'
per=tab(M/'per_case.csv');ss=tab('f4/per_seed.csv');recs=tab('f4/r15_recomputed.csv')
idx={(x['dataset'],x['model'],x['view']):x for x in ss}
labels={r['case_id']:r['dataset'] for r in tab(R/'audit/release.csv')}
rows=[];err=[]
def ck(t,k,v,y,a,eps=.00005):
 ok=abs(float(y)-float(a))<=eps
 rows.append(dict(table=t,method=k,item=v,value=y,recomputed=a,verdict='MATCH' if ok else 'MISMATCH'))
 if not ok:err.append(rows[-1])
def delta(ds,m,i):
 def val(code):return float(idx[ds,f'{m}-{i}',code+('-2D' if ds=='TEM-100' else '')+'-V0']['PQ'])
 return val('R7')-val('R0')
for q in tab(P/'table2.csv'):
 d=q['Dataset'];a=q['Method']
 for c in ['R0','R7','Delta_pp','Interaction_pp']:
  if not q[c]:continue
  if c in ['R0','R7']:vals=[float(idx[d,a+'-'+str(i),c+('-2D' if d=='TEM-100' else '')+'-V0']['PQ']) for i in [15,16,17]]
  else:vals=[100*(delta(d,a,i)-(delta(d,'H',i) if c.startswith('Inter') else 0)) for i in [15,16,17]]
  for stat,n in zip([mean,stdev],q[c].split(' ± ')):ck('table2',a,d+' '+c+' '+stat.__name__,n,stat(vals),.00005 if c.startswith('R') else .005)
 if q['W_T_L']!='NA':
  t=defaultdict(list)
  for r in per:
   k=r['case'];ok=k in labels
   if r['arm']!=a or r['view'] not in ['R0-V0','R7-V0']:continue
   if d=='Pyra' and 'pyra' not in k or d=='ME2-10' and 'pyra' in k or d.startswith('MB')==ok:continue
   t[labels.get(k,k)].append(float(r['PQ'])*(1 if r['view']=='R7-V0' else -1))
  v=[sum(j) for j in t.values()]
  for n,y in zip(q['W_T_L'].split('/'),[sum(x>1e-8 for x in v),sum(abs(x)<=1e-8 for x in v),sum(x< -1e-8 for x in v)]):ck('table2',a,d+' WTL',n,y,0)
for q in tab(P/'fig3_data.csv'):
 k=('small' if q['size']=='small' else 'other')+'_'+q['type']+'_'+q['aggregate']
 if not q['mean']:
  assert float(q['denominator_seed_mean'])==0 and all(not idx[q['dataset'],'IB-'+str(i),q['view']][k] for i in [15,16,17])
  continue
 vals=[float(idx[q['dataset'],'IB-'+str(i),q['view']][k]) for i in [15,16,17]]
 for f,stat in [('mean',mean),('sd',stdev)]:ck('fig3','IB',q['dataset']+k+q['view']+f,q[f],stat(vals),1e-8)
for code in ['table1','table1b','table1c','table2']:
 t=tab(P/(code+'.csv'));tex=(P/(code+'.tex')).read_text().splitlines()
 for row in t:
  k=row.get('Method')
  line=next(l for l in tex if l.startswith((k+' & ') if code!='table2' else (row['Dataset']+' & '+k+' & ')))
  for j,(col,val) in enumerate(row.items()):
   if not val or not val[0] in '0123456789-+':continue
   raw=line.split(' & ')[j]
   for value in re.findall(r'[+-]?\d+\.\d+',val):
    ck(code+'.tex',k,col,int(value in raw),1,0)
   if code.startswith('table1') and col.endswith(('PQ','mSA','Dice')) and val!='NA':
    best=max(float(z[col].split()[0]) for z in t if z[col]!='NA')
    ck(code+'.tex',k,col+' bold',int('textbf' in raw),int(float(val.split()[0])==best),0)
write('f4/extended_check.csv',rows)
print('cells',len(rows),'flags',len(err),err[:2])
cells=[]
for l in [["ME2-Beta","92.8","80.2","88.0","64.3","89.5","16.9","35.0","54.4","8.5","34.3"],["ME2-Jurkat","84.9","78.1","76.1","77.6","77.4","59.6","44.0","52.4","30.4","34.6"],["ME2-Macro","89.5","74.4","87.0","78.5","87.0","30.5","30.7","43.3","16.3","40.2"],["ME2-Mossy","83.4","40.9","68.9","89.6","89.9","6.6","6.1","27.0","34.4","36.9"],["ME2-Podo","90.4","91.6","91.6","87.4","91.0","27.3","35.4","58.3","25.7","39.0"],["ME2-Pyra","91.8","90.0","89.0","89.2","89.4","16.9","17.5","23.2","16.3","18.0"],["ME2-Sperm","91.6","85.9","92.0","86.9","92.7","60.8","16.8","63.7","15.6","34.6"],["ME2-Stem","71.7","67.0","72.5","71.9","79.8","37.3","31.8","35.5","25.7","31.9"],["Average","87.0","76.0","83.1","80.7","87.1","32.0","27.2","44.7","21.6","33.7"]]:
 for j,val in enumerate(l[1:]):
  name=['nnUNet-BC Scratch','MitoNet ZS','MitoNet FT','micro-SAM AMG','micro-SAM AIS FT'][j%5]
  cells.append(dict(paper='MitoEM 2.0 Table 4 p12',method=name,source=l[0],metric='semantic IoU' if j<5 else 'instance accuracy@50 Hungarian',published_pct=val,status='DIFFERENT_PROTOCOL',reason='per-source recipe and official assignment not reproduced',url='https://doi.org/10.1038/s41597-026-07731-0'))
for m in ['uSAM2-AIS','uSAM2-APG']:
 for g in ['ME2-11','MB-1-3D6','TEM-100']:
  for f in ['PQ','Dice','mSA']:cells.append(dict(paper='micro-sam v2',source=g,metric=f,method=m,status='NOT_REPORTED',reason='no verified paper cell for the identical release and checkpoint',url='https://github.com/computational-cell-analytics/micro-sam'))
write('f4/paper_crosswalk.csv',cells)
ma=tab(R/'manifest.csv');out=[]
for model in sorted(set(x['model'] for x in ma)):
 for track in ['ME2-10','MB-1-3D6','TEM-100','Pyra']:
  b=[r for r in ma if r['model']==model and r['track']==track]
  if not b:continue
  out.append(dict(model=model,track=track,views=len(b),state=b[0]['state'],**{k:'|'.join(sorted({r[k] for r in b})) for k in ['checkpoint','checkpoint_scope','engine','preprocess','protocol','score']}))
write('f4/baseline_identity.csv',out)
print('FT hashes',[(q['track'],q['checkpoint'][:12]) for q in out if q['model']=='MitoNet-FT'])
print(Counter(r['table'] for r in rows))

