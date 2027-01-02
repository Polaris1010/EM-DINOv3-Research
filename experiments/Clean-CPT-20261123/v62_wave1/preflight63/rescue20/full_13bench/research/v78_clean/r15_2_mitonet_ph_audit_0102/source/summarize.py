from mscore import *
from statistics import mean
import math
expected=list(jobs())
assert len(expected)==412 and len(set(x[2] for x in expected))==412
items={(m,k):read(f)['metrics'] for m,k,f in expected if f.exists()}
missing=[(m,k) for m,k,f in expected if not f.exists()]
met=['PQ','IoU','F1_50','F1_75','AP50','AP75','mSA','pred_cnt','gt_cnt','wheel_approx']
def tem_mean(mode):
 a=[v for (m,k),v in items.items() if m==mode]
 if len(a)==100:
  return dict(case='TEM',mode=mode,n=100,**{j:mean(v[j] for v in a) for j in met},pred_total=sum(v['pred'] for v in a),gt_total=sum(v['GT'] for v in a))
 return dict(case='TEM',mode=mode,n=len(a))
vols=[x for (m,k),x in items.items() if not m.startswith('T')]
write('per_image.csv',[x for (m,k),x in items.items() if m.startswith('T')])
write('per_volume.csv',vols)
tem=[tem_mean('T'+str(i)) for i in range(4)]
write('tem_100.csv',tem+[dict(case='TEM',mode='T4',n=0,status='NO_PIXEL_SIZE_METADATA')])
paper=tab(A/'f3/paper_cells.csv')
assert len(paper)==42
keys=['IoU','F1_50','F1_75','AP50','AP75','PQ']
selected={'TEM':tem[1],**{k:items.get(('C2' if k=='c_elegans' else 'STAR',k),{}) for k in mb}}
corpus=mb+['TEM']
rec=[]
for r in paper:
 i=r['row'];j=r['column'];p=float(r['P']);l=float(r['L']);q=selected[i].get(j)
 rec.append(dict(case=i,metric=j,Table1=p,R15=l,PaperSpec=q,paper_minus_R15_pp=(p-l)*100,protocol_pp=None if q is None else (q-l)*100,paper_minus_spec_pp=None if q is None else (p-q)*100,within_display=None if q is None else abs(q-p)<=.0005,status='MISSING' if q is None else 'PAPERSPEC_ADAPTER',note='SA at threshold as local AP proxy' if j.startswith('AP') else 'R15.1 scorer'))
write('mitonet_42cell_reconciliation.csv',rec)
old=[r for r in tab(A/'f3/m5_diagnostic.csv') if r['model']=='MitoNet-ZS']
assert len(old)==100 and len(set(r['case'] for r in old))==100
write('audit/matcher_sensitivity.csv',[dict(method=j,L=mean(float(r['L']) for r in old),score=mean(float(r[j]) for r in old),delta_pp=100*mean(float(r[j])-float(r['L']) for r in old)) for j in ('maxsum','greedy','maxcard','strict','epsilon_only','wheel')])
gaps=[]
for name,group in [('MB-1-3D6',mb),('TEM-100',['TEM'])]+[(i,[i]) for i in mb]:
 rows=[r for r in rec if r['case'] in group and r['metric']=='PQ']
 assert len(rows)==len(group)
 p=mean(r['Table1'] for r in rows);l=mean(r['R15'] for r in rows)
 t=dict(dataset=name,Paper=p,R15=l,gap_pp=(p-l)*100,official_scoring='UNKNOWN')
 if all('PQ' in selected[k] for k in group):
  q=mean(selected[k]['PQ'] for k in group);o=mean(selected[k]['wheel_approx'] for k in group)
  t.update(PaperSpec=q,unallocated_after_protocol_pp=(p-q)*100,empanada_017_approx=o)
  for label,value in [('protocol',q-l),('scoring_proxy',o-q),('residual_proxy',p-o)]:
   t[label+'_pp']=value*100;t[label+'_pct']=100*value/(p-l) if p!=l else None
  assert abs(sum(t[h+'_pp'] for h in ('protocol','scoring_proxy','residual_proxy'))-t['gap_pp'])<1e-10
 gaps.append(t)
write('gap_decomposition.csv',gaps)
beta_rows=[read(f) for f in sorted(Path('audit').glob('BETA*.json'))]
save('beta_audit.json',dict(results=beta_rows,coordinates='ZYX inclusive. 8 shape-compatible, 40 integer centre shifts floor((target-permuted)/2), zero-extended union, no scaling or cropping penalty forgiveness.',gray='Beta01 only, raw zero intensity replaced with fixed training mean. No other changes.'))
write('audit/beta_transforms.csv',[dict(case=r['metrics']['case'],**q) for r in beta_rows for q in r.get('transforms',[])])
orig={r['case']:r for r in tab(A/'f3/per_image.csv') if r['model']=='MitoNet-ZS'}
compare=[]
for (m,k),v in items.items():
 if m=='T0':
  compare.append(dict(mode=m,case=k,partition_equal=v.get('same_T0'),max_diff=max(abs(v[j]-float(orig[k][j])) for j in ('PQ','IoU','F1_50','F1_75','mSA'))))
 if m=='C0':compare.append(dict(mode=m,case=k,max_diff=max(abs(v[r['metric']]-r['R15']) for r in rec if r['case']==k)))
write('audit/reproduction.csv',compare)
if __name__=='__main__':
 for v in tem+vols:print(v['mode'],v['case'],*(round(v.get(k,-1),6) for k in met))
 for z in gaps[:2]:print(z)
 print(len(compare),sum(i.get('partition_equal',False) for i in compare),max((i['max_diff'] for i in compare),default=None))
