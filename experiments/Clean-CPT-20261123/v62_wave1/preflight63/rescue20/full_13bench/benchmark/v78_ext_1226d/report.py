from data78 import *
import csv,statistics as st
metrics='PQ mSA Dice SQ RQ TP FP FN instances'.split()
rows=[];summary=[]
for j in models:
 for ds,ks in [('MB1-6',keys[:6]),('ME2-10',keys[6:]),('Pyra',[ts.pyra]),('ME2-11',keys[6:]+[ts.pyra])]:
  if ds in ['Pyra','ME2-11'] and not (path(j,ts.pyra)/'SCORED').exists():continue
  data=[]
  for k in ks:
   d=path(j,k)
   if not (d/'SCORED').exists():continue
   rec=json.load(open(d/'READY'))
   a=json.load(open(d/'BCD.json'))
   assert {x['volume'] for x in a}=={'V0','V15'} and len(a)==2
   for x in a:
    assert x['model']==j and x['case']==k
    x['instances']=x['TP']+x['FP']
    row=dict(model=j,dataset=ds,case=k,volume=x['volume'],**{m:x[m] for m in metrics},seconds=rec['cost']['seconds'],peak_gpu=rec['cost']['peak_gpu'])
    data.append(row)
    if ds!='ME2-11':rows.append(row)
  if len(data)!=2*len(ks):continue
  for v in ['V0','V15']:
   group=[r for r in data if r['volume']==v]
   out=dict(model=j,dataset=ds,n=len(group),volume=v)
   for m in metrics:
    a=[r[m] for r in group if r[m]!=None]
    out[m]=sum(a) if m in metrics[5:] else st.mean(a) if a else None
   out['SQ_n']=sum(r['SQ']!=None for r in group)
   summary.append(out)
   print(j,ds,v,*[round(out[m],4) if out[m]!=None else 'NA' for m in metrics])
for name,a in [('volumes',rows),('macro',summary)]:
 if not a:continue
 t=Y/(name+'.'+str(os.getpid())+'.tmp')
 with t.open('x') as out:
  cw=csv.DictWriter(out,fieldnames=list(a[0]));cw.writeheader();cw.writerows(a)
 t.replace(Y/(name+'.csv'))
