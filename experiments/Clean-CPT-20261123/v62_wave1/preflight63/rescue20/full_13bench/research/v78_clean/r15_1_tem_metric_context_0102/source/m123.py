from independent import *
import tifffile,statistics
log('F3','start','Does scoring alone account for the paper discrepancy? same pixels, IDs, and weights','Unidentified checkpoint, voting, scale, or ROI',['audit/plan.yaml',R/'source/scoring.py'])
tests()
t=tab(R/'tem/manifest_100.csv')
rows=[];out=[]
a=tab(R/'tem/per_image.csv')
for u in t:
 k=u['image_id'];gt=tifffile.imread(u['label']);assert sha(u['label'])==u['gt_sha']
 for r in [v for v in a if v['case']==k]:
  m=r['model'];v=r['view']
  p=R/'pred'/('tem_'+m)/(k+'.npy') if v=='native' else R/'tem/scored'/m/(k+'_'+v+'.npy')
  assert sha(p)==r['pred_sha']
  b=np.load(p);h=counts(gt,b);h1=acc(gt[None],b[None],None)
  assert h==h1
  z,d=independent(*h)
  orig,e=stat(*h1)
  assert d==e['hit']
  diff=max(abs(z[f]-float(r[f])) for f in z.keys()&r.keys() if r[f])
  assert diff<=1e-10 and all(abs(orig[f]-float(r[f]))<=1e-10 for f in orig.keys()&r.keys() if r[f] and orig[f]!=None)
  assert abs(orig['PQ']-orig['RQ']*(orig['SQ'] or 0))<1e-10
  cut,_=independent(*counts(islands(gt),islands(b)))
  rows.append(dict(model=m,case=k,view=v,M0=orig['PQ'],M2=stat(*h)[0]['PQ'],max_error=diff,split4=cut['PQ'],**z))
 if len(rows)%280==0:print(len(rows))
write('f3/per_image.csv',rows)
for m,v in sorted(set((r['model'],r['view']) for r in rows)):
 b=[r for r in rows if (r['model'],r['view'])==(m,v)]
 assert len(b)==100
 mean=lambda c:statistics.mean(r[c] for r in b)
 out.append(dict(model=m,view=v,n=len(b),M0=mean('M0'),M1=mean('PQ'),M2max=max(abs(r['M2']-r['PQ']) for r in b),M3=sum(r['PQ']*(r['GT']+r['pred']) for r in b)/sum(r['GT']+r['pred'] for r in b),strict=mean('strict'),eq50=sum(r['eq50'] for r in b),split4=mean('split4'),label='DIAGNOSTIC'))
write('f3/pq_dimension.csv',out)
log('F3','mid','M0 and independent integer tables agree across 2800 partitions','Pooling and connectivity change estimand',['f3/unit_tests.csv','f3/pq_dimension.csv'],'PASS')

