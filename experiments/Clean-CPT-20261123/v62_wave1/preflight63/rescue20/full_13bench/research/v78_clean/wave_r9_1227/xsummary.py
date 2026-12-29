from ext9 import *
def report():
 data=[];summary=[]
 for m in arms:
  d=[]
  for k in keys:
   p=scored(m,k)
   if not p.exists():continue
   x=read(p)
   assert len(x)==2 and {i['view'] for i in x}=={'V0','V15'}
   assert all(i['case']==k and i['model']==m and i['TP']+i['FP']==i['pred'] and i['FN']+i['TP']==i['GT'] for i in x)
   d.extend(x)
  data.extend(d)
  for ds,n in [('MB1',6),('ME2-10',10)]:
   for v in ['V0','V15']:
    s=[x for x in d if x['benchmark']==ds and x['view']==v]
    t=dict(model=m,dataset=ds,view=v,n=len(s),planned=n,locked=True)
    for f in 'PQ mSA Dice SQ RQ TP FP FN pred bgFP recall sec peak'.split():
     z=[x[f] for x in s if x[f]!=None]
     t[f]=np.mean(z) if len(s)==n and len(z)>0 else None
     if f=='SQ':t['nSQ']=len(z)
    summary.append(t)
 table(ext/'per_case.csv',data)
 table(ext/'summary.csv',summary)
 print(time.ctime(),len(data)//2,'/128')
 return len(data)==256
while not report():timewait(120)
dump(ext/'COMPLETE.json',dict(n=256,sha=sha(ext/'per_case.csv'),read_only=True))
