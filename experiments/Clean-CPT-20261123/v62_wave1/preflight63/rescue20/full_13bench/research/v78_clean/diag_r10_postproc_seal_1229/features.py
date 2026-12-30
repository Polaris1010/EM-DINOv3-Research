from prepare import *
from collections import defaultdict
def pancakes(t):
 f=t['features']
 return (f['zmax']==f['zmin'])&(f['zmin']>0)&(f['zmax']<t['Z']-1)
def tpmap(g,keep):
 p={j:n for j,n in g.pred.items() if keep[j]}
 h={(i,j):n for (i,j),n in g.overlaps.items() if keep[j]}
 return {i:j for i,(j,_) in matching(g.gt,p,h,50).items()}
def audit():
 rows=[];qc=[]
 for m,k in itertools.product(models[:2],V):
  t=rd(m,k);f=t['features'];g=t['graph'];pa=pancakes(t)
  matched=tpmap(g,f['size']>0)
  inv={j:i for i,j in matched.items()}
  gt2pred=Counter(i for i,j in g.overlaps);h=defaultdict(list)
  for (i,j),n in g.overlaps.items():h[j].append((-n,i))
  for j in g.pred:
   owner=inv.get(j)
   if owner is not None:label='TP_small' if g.gt[owner]<t['K'] else 'TP_large'
   elif not h[j]:label='bgFP'
   else:
    major=min(h[j])[1];label='Split_FP' if gt2pred[major]>=2 else 'Other_FP'
   rows.append(dict(model=m,case=k,pred=j,matched=owner,label=label,meanB=f['bmean'][j],p90B=f['bp90'][j],maxD=f['dmax'][j],p90D=f['dp90'][j],zmin=f['zmin'][j],zmax=f['zmax'][j],single=int(pa[j])))
  r=prev(m,k)['B1']
  assert len(inv)==r['TP'] and len(g.pred)==r['FP']+r['TP']
  qc.append(dict(model=m,case=k,valid_pred=len(g.pred),no_valid_overlap=len(f['size'])-1-len(g.pred)))
 table(X/'ib_instances.csv',rows)
 table(X/'ib_roi.csv',qc)
 out=[]
 for m in ['IB-15','IB-16','IB-pooled']:
  sets=defaultdict(list)
  for a in rows:
   if m!='IB-pooled' and a['model']!=m:continue
   sets[a['label']].append(a)
   if a['label'].startswith('TP'):sets['TP'].append(a)
   if a['case']=='me2-stem_val01' and a['label']=='TP_small':sets['Stem_TP_small'].append(a)
  for label in ['TP_large','TP_small','Stem_TP_small','bgFP','Split_FP','TP','Other_FP']:
   tt=sets[label];n=len(tt);s=sum(a['single'] for a in tt)
   for f in ['meanB','p90B','maxD','p90D']:
    q=np.percentile([a[f] for a in tt],[10,25,50,75,90]) if n else [None]*5
    out.append(dict(model=m,category=label,n=n,single_n=s,single_rate=rate(s,n),feature=f,**dict(zip(['p10','p25','p50','p75','p90'],q))))
 table(X/'feature_audit_ib.csv',out)
 dump(X/'FEATURE_OK',dict(hash=sha(X/'feature_audit_ib.csv'),instances=len(rows),time=time.time()))
 print('audit finished',len(rows),time.ctime())
if __name__=='__main__':
 while not all(fn(m,k).is_file() for m,k in itertools.product(models[:2],V)):
  if (X/'seal_cpu.log').read_text().splitlines()[-1].startswith('END '):raise RuntimeError('missing IB')
  time.sleep(10)
 audit()
