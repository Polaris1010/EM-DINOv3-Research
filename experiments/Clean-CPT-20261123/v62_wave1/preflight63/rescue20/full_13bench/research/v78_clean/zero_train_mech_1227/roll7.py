from plan import *
import pandas as pd
g=U/'geometry';d=U/'fusion';a=U/'abba'
for nm in ['G1','G2','labelgrid']:
 x=pd.read_csv(g/(nm+'.csv')); x['source']=x.case.str.partition('_')[0]
 if nm=='labelgrid':
  z=x.groupby('case')[['n','conflict','contact','contact_conflict']].sum()
  print(z.sum().to_dict());z.to_csv(g/'grid_cases.csv');continue
 group=['source'] if nm=='G1' else ['source','contact','model']
 t=x.groupby(group).mean(numeric_only=True).reset_index()
 t.to_csv(g/(nm+'_source.csv'),index=False)
 if nm=='G2':
  print(t[t.contact==1].groupby('model')[['pearson','pair_r','within','coverage']].mean().round(4))
 else:print(x[['complete','touch','clipbad']].sum().to_dict())
q=pd.read_csv(d/'per_case.csv')
for m in ['P','15','16','10']:
 s=q[(q.model==m)&(q.volume=='V15')&(q.variant=='unit')]
 print(m,s[['new_vs_P','new_direct','new_shared']].sum().tolist())
for m in M:
 a0=pd.read_csv(d/('patch'+m+'.csv'))
 s=a0[a0.layer==2]
 print(m,len(s),s.rho.mean(),s.point.mean(),s.small.max())
print('keys',len(q)//2)
