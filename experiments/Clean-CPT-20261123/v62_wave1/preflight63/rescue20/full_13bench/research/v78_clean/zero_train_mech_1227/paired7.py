from plan import *
import pandas as pd
d=U/'fusion'
def build():
 q=pd.read_csv(d/'per_case.csv')
 q['src']=q.case.str.partition('_')[0]
 q.model=q.model.astype(str)
 assert not q.duplicated(['model','case','variant','volume']).any()
 meas=['PQ','mSA','Dice','fgDice','TP','FP','FN','shared_rate','pair','splitID','cluster','zero','all_low','all_dpass','all_passed','all_independent','contact_recall','small_recall']
 diffs=[];roll=[];ranges=[]
 for (m,v),b in q.groupby(['model','volume']):
  for j in order(m):
   for ref in dict.fromkeys([base(m,j),'unit']+(['ABAB','Bxy'] if j=='ABBA' else ['a008'] if j=='an008' else [])):
    if ref==j:continue
    i=b[b.variant==j].set_index('case');r=b[b.variant==ref].set_index('case')
    c=i.index.intersection(r.index)
    if not len(c):continue
    vals=i.loc[c,meas]-r.loc[c,meas]
    vals['src']=i.loc[c,'src']
    vals['config']=j;vals['baseline']=ref;vals['model']=m;vals['volume']=v
    diffs.append(vals.reset_index())
    if len(c)!=11:continue
    macro=vals.groupby('src')[meas].mean()
    rng=np.random.default_rng(20261227)
    for metric in meas:
     p=macro[metric].dropna().values
     if not len(p):continue
     ci=np.quantile(rng.choice(p,size=(4096,len(p))).mean(1),[.025,.975])
     roll.append(dict(model=m,volume=v,config=j,ref=ref,metric=metric,n=len(p),cases=vals[metric].count(),delta=p.mean(),lo=ci[0],hi=ci[1],positive=sum(p>0),negative=sum(p<0)))
  for k,a in b[b.variant.isin(phases)].groupby('case'):
   if len(a)==6:ranges.append(dict(model=m,volume=v,case=k,**{l:a[l].max()-a[l].min() for l in meas}))
 if diffs:table(d/'paired_case.csv',pd.concat(diffs).to_dict('records'))
 if roll:table(d/'paired_macro.csv',roll)
 if ranges:table(U/'abba/phase_ranges.csv',ranges)
if __name__=='__main__':build()
