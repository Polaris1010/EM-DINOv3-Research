from work import *
import pandas as pd
post=lambda name:pd.read_csv(W/(name+'.csv'))
def output(name,frame):
 p=W/(name+'.csv')
 if not p.exists():
  f=W/(name+'.tmp');frame.to_csv(f,index=False,mode='x');os.link(f,p)
def source(d):return d['case'].str.split('_').str[0].str[4:]
def matrix():
 rows=[]
 for c in V:
  for v in ['V0','V15']:
   s=load('H-16',c,v)[0];r=ref[c,'O00',v]
   assert all(abs(float(r[k])-s[k])<1e-8 for k in 'PQ shared merge split TP FP FN'.split())
   rows.append(dict(case=c,view=v,mode='T00',hash=s['marker'],**{k:s[k] for k in 'PQ shared merge split TP FP FN bgFP'.split()}))
 out=pd.concat([pd.DataFrame(rows)]+[post(c+'.'+k) for c in V for k in modes],ignore_index=True)
 out['source']=source(out)
 assert len(out)==132 and not out.duplicated(['case','mode','view']).any()
 for _,g in out.groupby('case'):
  assert g[g['mode'].isin(['T00','T01_fg','T01_all'])]['hash'].nunique()==1
  assert g[g['mode'].isin(['T10_all','T11'])]['hash'].nunique()==1
  assert (g.TP+g.FN).nunique()==1
  assert (g.bgFP<=g.FP).all()
  assert g.groupby('mode').shared.nunique().max()==1
 output('per_case',out)
 by=out.groupby(['view','source','mode']).mean(numeric_only=True)
 agg=by.groupby(['view','mode']).mean()
 assert len(by)==96
 output('per_source',by.reset_index());output('macro8',agg.reset_index())
 output('macro11',out.groupby(['view','mode']).mean(numeric_only=True).reset_index())
 a=by.PQ.unstack()
 q=pd.DataFrame(dict(background=a.T10_all-a.T10_fg,foreground=a.T10_fg-a.T00,terrain=a.T01_fg-a.T00,background_terrain=a.T01_all-a.T01_fg,interaction=a.T11-a.T10_all-a.T01_all+a.T00,total=a.T11-a.T00))*100
 assert np.allclose(q.iloc[:,:5].sum(axis=1),q.total,atol=1e-10,rtol=0)
 output('contributions_pp',q.reset_index())
 print(agg[['PQ','shared','bgFP','merge','split','TP','FP','FN']].round(5).to_string())
 print(q.round(3).to_string());print(q.groupby('view').mean().round(4))
def errors():
 rows=[];details=[];hists=[]
 for c in V:
  for m in ['H-16','HM-16','PH-16']:
   k=c+'_'+m
   rows.append(post(k+'.dist'))
   p=np.load(k+'.details.npz')
   details.append(pd.DataFrame(dict(case=c,model=m,gtid=p['ids'],vox=p['vox'],K=int(p['K']),small=p['vox']<p['K'],target=p['gt'],prediction=p['pred'],bias=p['pred']-p['gt'])))
   for region,h in zip(['BG','Touch','Core'],p['hist']):
    for j,v in enumerate(h):hists.append(dict(case=c,model=m,region=region,lower=j/20,upper=(j+1)/20,count=v))
 d=pd.concat(rows,ignore_index=True);d['source']=source(d)
 assert not d.duplicated(['model','case','region']).any()
 z=pd.concat(details);assert not z.duplicated(['model','case','gtid']).any()
 assert z.groupby(['case','gtid']).size().min()==3
 output('peak_per_gt',z);output('histogram_D',pd.DataFrame(hists)); output('errors_per_case',d)
 cols=['MAE','Bias','meanD','meanGT','passD','passBCD','low','high','p10','p25','p50','p75','p90','p99']
 by=d.groupby(['model','region','source'])[cols].mean()
 macro=by.groupby(['model','region']).mean()
 macro['sources']=by.groupby(['model','region']).size()
 macro['N']=d.groupby(['model','region']).N.sum()
 output('errors_macro',macro.reset_index());output('errors_by_source',by.reset_index())
 print(macro[['MAE','Bias','meanD','meanGT','passD','passBCD','p10','p50','p90','sources','N']].round(4).to_string())
if __name__=='__main__':
 if all((W/(c+'.'+k+'.csv')).exists() for c in V for k in modes):matrix()

 if all((W/(c+'_'+m+'.dist.csv')).exists() for c in V for m in ['H-16','HM-16','PH-16']):errors()

