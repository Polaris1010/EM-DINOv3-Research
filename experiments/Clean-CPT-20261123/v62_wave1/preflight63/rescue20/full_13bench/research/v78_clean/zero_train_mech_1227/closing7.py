from pre import *
from plan import *
import pandas as pd
import paired7
d=U/'fusion';g=U/'geometry';e=U/'abba'
def outputs():
 q=pd.read_csv(d/'per_case.csv')
 assert len(q)==880
 paired7.build()
 rows=[];keys=[]
 for k in V:
  for m in M:
   for j in order(m):
    a=read(result(m,k,j))
    keys.append(dict(model=m,case=k,job=j,key=a['info']['key'],mark=a['info']['marker'],score=sha(result(m,k,j)),prob=sha(root(m,k,j)/'ready') if j!='unit' else sha(folder(m,k)/'READY')))
    if j not in phases:continue
    x=read(e/'paths'/(key(m,k,j)+'.json'))
    assert x['key']==fingerprint(m,k,j)
    assert len(x['paths'])==len(a['interfaces'])
    c=Counter(s[2] for s in x['paths'])
    rows.append(dict(model=m,case=k,phase=j,total=len(x['paths']),**{i:c[i] for i in ['direct','background_bypass','requires_third_ID','invalid_region_only','missing_core','no_path_at_fixed_gate']}))
 table(e/'path_counts.csv',rows)
 table(U/'audit/key_checks.csv',keys)
 a=pd.read_csv(d/'paired_macro.csv')
 mask=a.metric.eq('PQ') & a.volume.eq('V0')
 print(a[mask][['model','config','ref','delta','positive']].round(5).to_string(index=False))
 q['source']=q.case.str.partition('_')[0]
 s=q.groupby(['model','volume','variant','source']).mean(numeric_only=True).reset_index()
 s.to_csv(d/'source_breakdown.csv',index=False)
 return q
if __name__=='__main__':outputs()
