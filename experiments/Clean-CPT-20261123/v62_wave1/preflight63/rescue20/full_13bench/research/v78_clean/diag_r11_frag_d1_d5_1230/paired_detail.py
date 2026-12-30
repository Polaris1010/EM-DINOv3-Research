from pathlib import Path
import csv,os,json,sys,hashlib
import pandas as pd,numpy as np
A=Path(__file__).resolve().parent
K=['case','seed','view','gt']
files=sorted(Path(os.environ.get('preD',A)).glob('1?_me2-*_val0?.csv'))
assert files
df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
assert not df.duplicated(K+['arm']).any()
assert df.groupby(K).size().eq(3).all()
df['source']=df['case'].str.split('_').str[0]
df['multi']=(df.nmarker>=2).astype(int)
df['D_two']=((df.join_D==0)&(df.join_gt26==1)).astype(int)
df['direct']=((df.reason!='same_marker_cc6') & (df.local1>0)&(df.local2>0)).astype(int)
df['substantial']=(df.owned==1).astype(int)
df['noise']=(df.split-df.bulk)
def write(q,n):q.to_csv(A/(n+'.csv'),index=False)
write(df,'instance_anatomy')
x={m:g.set_index(K).sort_index() for m,g in df.groupby('arm')}
out=[]
for left,right in [('H','IB'),('H','HN'),('HN','IB')]:
 a=x[left];b=x[right]
 t=b.copy();t['comparison']=left+'->'+right
 for c in ['split','bulk','owned','tp','nmarker','reason','dmax','core','dpass','multi','pieces','edges','matched','D_two']:
  t['before_'+c]=a[c]
  if c not in ['reason','edges']:t['delta_'+c]=b[c]-a[c]
 for c in ['split','bulk','owned']:
  t['added_'+c]=(t['delta_'+c]>0).astype(int)
  t['gone_'+c]=(t['delta_'+c]<0).astype(int)
 t['lost']=((a.tp==1)&(b.tp==0)).astype(int)
 t['gained']=((a.tp==0)&(b.tp==1)).astype(int)
 t['marker_gain']=((a.nmarker<=1)&(b.nmarker>=2)).astype(int)
 t['HN_split']=x['HN'].split;t['HN_bulk']=x['HN'].bulk;t['HN_tp']=x['HN'].tp
 t['HN_reason']=x['HN'].reason
 t['weak_second']=(b.cover2<.1).astype(int)
 t['IB_BC_with_prior_D']=b[left+'_ibBC_otherD'] if right=='IB' else np.nan
 t['prior_BC_with_IB_D']=b[left+'_otherBC_ibD'] if right=='IB' else np.nan
 t['bc_detail']=np.select([(b.join_B==0)&(b.join_C==0),b.join_B==0,b.join_C==0,b.join_BC==0],['B_and_C','B','C','joint_BC'],default='none')
 t['multilocal20']=((b.local1>=20)&(b.local2>=20)).astype(int)
 out.append(t.reset_index())
p=pd.concat(out,ignore_index=True);p['N']=1
write(p,'transitions')
write(p[(p.comparison=='H->IB')& (p.added_split==1)],'IB_new_split')
keys=['comparison','view','seed']
metrics='N before_split split added_split gone_split delta_split before_bulk bulk added_bulk gone_bulk delta_bulk before_owned owned added_owned gone_owned delta_owned before_multi multi before_tp tp gained lost'.split()
for extra,lab in [([], 'by_seed'),(['case'],'by_case')]:
 write(p.groupby(keys+extra)[metrics].sum().reset_index(),lab)
def group(t,key):
 return t.groupby(key)['N lost gained weak_second owned bulk marker_gain multi direct D_two multilocal20 HN_split HN_bulk HN_tp'.split()].sum().reset_index()
for c in ['split','bulk','owned']:
 t=p[p['added_'+c]==1]
 write(group(t,keys+['reason']),'added_'+c+'_mechanism')
 write(group(t,keys+['case']),'added_'+c+'_source')
 write(group(t,keys),'added_'+c+'_net')
v=p[p.view.eq('V0')]
sel=v[(v.comparison=='H->IB')&v.added_split.eq(1)]
print('files',len(files),'unique GTs',len(sel[['case','gt']].drop_duplicates()))
print(group(sel,['reason']).to_string(index=False))
print(group(sel[sel.bulk==1],['reason']).to_string(index=False))
print(group(sel[sel.lost==1],['reason']).to_string(index=False))
print(group(sel,['seed']).to_string(index=False))
print(v.groupby(['comparison','seed'])[metrics].sum().to_string())
if len(files)==33:
 assert len(df)==3347*27
 assert df.groupby(['view','seed','arm']).small.sum().eq(894).all()
 assert all(df[df.arm==m].groupby(['case','seed','view']).size().equals(df[df.arm=='H'].groupby(['case','seed','view']).size()) for m in ['IB','HN'])
 for n,grp in v.groupby(['comparison','seed']):
  assert grp.delta_tp.sum()==grp.gained.sum()-grp.lost.sum()
 data=p[(p.comparison=='H->IB')&p.added_split.eq(1)]
 write(data.groupby(['view','seed','case','reason'])[['N','lost','gained','direct','D_two','weak_second','bulk']].sum().reset_index(),'mechanism_by_case')


